"""Rank evidence and bound the complete serialized tool result."""

import json
import os
import re
import tempfile
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from .index import digest
from .sources import allowed, ignored_now
from .hybrid_search import reciprocal_rank_fusion


@lru_cache
def tokenizer():
    folder = os.getenv(
        "TIKTOKEN_CACHE_DIR",
        os.getenv(
            "DATA_GYM_CACHE_DIR", os.path.join(tempfile.gettempdir(), "data-gym-cache")
        ),
    )
    # No implicit network on cold start.
    if folder and (Path(folder) / "9b5ad71b2ce5302211f9c61530b329a4922fc6a4").is_file():
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    return None


def cost(s):
    enc = tokenizer()
    return len(enc.encode_ordinary(s)) if enc else len(s.encode())


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def search(index, query="", budget=2048, limit=8, ref=None, semantic=None, offset=0):
    if not 256 <= budget <= 32768 or not 1 <= limit <= 30 or offset < 0:
        raise ValueError("Invalid budget, limit or offset")
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower())))[:24]
    if not ref and (not terms or len(query) > 1024):
        raise ValueError("Provide a short searchable question")
    # One UTF-8 byte per token is a conservative bound for byte-level BPE.
    result = {
        "index": index.status(),
        "budget_unit": "cl100k_base" if tokenizer() else "utf8_bytes",
        "results": [],
    }
    hits = result["results"]
    with closing(index.connect()) as db:
        roots = index.roots(db)
        if ref:
            rows = db.execute("SELECT * FROM docs WHERE ref=?", (ref,)).fetchall()
        else:
            expr = " OR ".join('"' + w + '"' for w in terms)
            rows = db.execute(
                "SELECT * FROM docs WHERE docs MATCH ? ORDER BY bm25(docs,0.25,0,0,1),ref LIMIT 100",
                ("body : (" + expr + ")",),
            ).fetchall()
            if semantic:
                rows = semantic.rank(db, query, rows)
        # When the query is a single symbol, prefer its declaration over an import.
        if not ref and query.strip().isidentifier():
            declaration = re.compile(
                r"^\s*(?:async\s+)?(?:class|def|function|interface|struct|fn)\s+"
                + re.escape(query.strip())
                + r"\b",
                re.MULTILINE,
            )
            rows.sort(key=lambda row: not declaration.search(row["body"]))
        seen = set()
        valid = {}
        for r in rows:
            p = Path(r["path"])
            root = next((x for x in roots if p.is_relative_to(x)), None)
            if not root or not allowed(root, p):
                continue
            if p not in valid:
                try:
                    valid[p] = (
                        not ignored_now(root, p) and digest(p.read_bytes()) == r["hash"]
                    )
                except OSError:
                    valid[p] = False
            if not valid[p]:
                continue
            text = r["body"]
            key = " ".join(text.split())
            if key in seen:
                continue
            seen.add(key)
            start = offset if ref else 0
            if start >= len(text):
                continue
            source = (
                (
                    "workspace"
                    if root == index.root
                    else "shared-" + digest(str(root).encode())[:8]
                )
                + "/"
                + p.relative_to(root).as_posix()
            )
            item = {
                "path": source,
                "section": r["section"],
                "line": r["line"],
                "ref": r["ref"],
                "offset": start,
                "text": "",
            }
            hits.append(item)
            remaining = budget - cost(encode(result)) - 15
            if tokenizer():
                remaining *= 3
            if remaining < 16:
                hits.pop()
                continue
            if not ref and len(text.encode()) > remaining:
                pos = min(
                    (text.lower().find(t) for t in terms if t in text.lower()),
                    default=0,
                )
                start = max(0, pos - remaining // 6)
            item["offset"] = start
            item["line"] += text.count("\n", 0, start)
            excerpt = text[start : start + remaining]
            while excerpt:
                item["text"] = excerpt
                item["next"] = (
                    start + len(excerpt) if start + len(excerpt) < len(text) else None
                )
                extra = cost(encode(result)) - budget
                if extra <= 0:
                    break
                excerpt = excerpt[: -max(1, extra)]
            if not excerpt:
                hits.pop()
            if len(hits) >= limit:
                break
    return result


class Semantic:
    """Optional local FastEmbed backend. Download only during explicit setup."""

    model = "BAAI/bge-small-en-v1.5"

    def __init__(self, download=False):
        from fastembed import TextEmbedding

        self.encoder = TextEmbedding(
            model_name=self.model, local_files_only=not download
        )

    def update(self, index):
        with closing(index.connect()) as db:
            rows = db.execute(
                "SELECT d.ref,d.body FROM docs d LEFT JOIN vectors v ON d.ref=v.ref WHERE v.model IS NULL OR v.model!=? LIMIT 64",
                (self.model,),
            ).fetchall()
            if not rows:
                return
            vectors = self.encoder.passage_embed([r["body"] for r in rows])
            for r, v in zip(rows, vectors):
                with db:
                    db.execute(
                        "INSERT OR REPLACE INTO vectors SELECT ?,?,? WHERE EXISTS(SELECT 1 FROM docs WHERE ref=?)",
                        (r["ref"], self.model, v.astype("float32").tobytes(), r["ref"]),
                    )
        return len(rows)

    def rank(self, db, q, rows):
        import numpy as np

        v = next(self.encoder.query_embed(q))
        candidates = db.execute(
            "SELECT ref,vec FROM vectors WHERE model=?", (self.model,)
        )
        import heapq

        top = heapq.nlargest(
            60,
            (
                (float(np.frombuffer(row["vec"], dtype="float32") @ v), row["ref"])
                for row in candidates
            ),
        )

        def wrap(ids):
            return [{"chunk": SimpleNamespace(chunk_id=i)} for i in ids]

        fused = reciprocal_rank_fusion(
            wrap([i for _, i in top]), wrap([r["ref"] for r in rows]), 0.45, 0.55
        )
        ids = [hit["chunk"].chunk_id for hit in fused]
        lookup = {
            r["ref"]: r
            for r in db.execute(
                "SELECT * FROM docs WHERE ref IN (" + ",".join("?" for _ in ids) + ")",
                ids,
            )
        }
        return [lookup[i] for i in ids if i in lookup]
