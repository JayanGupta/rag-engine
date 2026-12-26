"""File-level labelled smoke benchmark. Never invokes an agent."""

import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from rag_engine.index import Index
from rag_engine.search import Semantic, cost, encode, search

CASES = {
    "original": (
        "d54cb9c91bd3c05e40bb6487435852e3f7b44bd7",
        "src/rag_engine",
        """
chunking|Where does split_text_into_chunks handle overlap?
chunking|How is a document split into smaller pieces?
bm25_search|Okapi term frequencies
bm25_search|Where are sparse keyword scores calculated?
hybrid_search|reciprocal_rank_fusion
hybrid_search|merge dense and sparse rankings
embeddings|cosine similarity
embeddings|fallback hash embedding dimension
vector_store|store and clear vectors
documents|load_pdf_file
documents|serialize documents to JSONL
generator|extractive fallback answer
generator|format context citations
eval|evaluate_faithfulness
pipeline|orchestrate retrieval and answer generation
""",
    ),
    "click": (
        "934813e4d421071a1b3db3973c02fe2721359a6e",
        "src/click",
        """
termui|ask for confirmation in terminal
termui|echo_via_pager
utils|format_filename
utils|open file atomic writes
decorators|make_pass_decorator
decorators|confirmation_option
core|invoke subcommand group
core|parameter value from environment
testing|CliRunner isolated_filesystem
exceptions|BadParameter format_message
types|IntRange clamp
types|path exists readable writable
shell_completion|bash completion script
formatting|wrap_text preserve paragraphs
globals|get_current_context
""",
    ),
}


def run(name, base, semantic):
    rev, folder, labels = CASES[name]
    repo = base / name
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        == rev
    )
    root = repo / folder
    with tempfile.TemporaryDirectory() as tmp:
        idx = Index(root, tmp)
        start = time.perf_counter()
        idx.sync()
        if semantic:
            while semantic.update(idx):
                pass
        build = round(time.perf_counter() - start, 3)
        rows = []
        texts = {p.name: p.read_text("utf8").lower() for p in root.glob("*.py")}
        for case in labels.strip().splitlines():
            target, q = case.split("|")
            expected = target + ".py"
            assert expected in texts
            terms = set(q.lower().split())
            counts = {f: sum(t.count(w) for w in terms) for f, t in texts.items()}
            baseline = sorted(
                [f for f in counts if counts[f]], key=lambda f: (-counts[f], f)
            )[:5]
            begin = time.perf_counter()
            response = search(idx, q, 4096, 5, semantic=semantic)
            ms = round((time.perf_counter() - begin) * 1000, 2)
            names = [Path(item["path"]).name for item in response["results"]]

            def rank(files):
                return files.index(expected) + 1 if expected in files else 0

            rows.append(
                dict(
                    query=q,
                    target=expected,
                    baseline=rank(baseline),
                    engine=rank(names),
                    ms=ms,
                    units=cost(encode(response)),
                )
            )
        summary = {
            k: {
                "hits_at_5": sum(bool(r[k]) for r in rows),
                "mrr_at_5": round(
                    statistics.mean(1 / r[k] if r[k] else 0 for r in rows), 3
                ),
            }
            for k in ("baseline", "engine")
        }
        return dict(
            commit=rev,
            mode="hybrid" if semantic else "lexical",
            unit=response["budget_unit"],
            build_seconds=build,
            summary=summary,
            rows=rows,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("--semantic", action="store_true")
    a = p.parse_args()
    model = Semantic() if a.semantic else None
    print(json.dumps({n: run(n, a.base, model) for n in CASES}, indent=2))
