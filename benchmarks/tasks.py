"""Print a prompt or grade an isolated solution checkout. No model calls."""

import argparse
import sys
import tempfile
from pathlib import Path

tasks = [
    "In chunking, reject nonpositive chunk_size with ValueError.",
    "Reject chunk_overlap outside [0, chunk_size) with ValueError.",
    "Make VectorStore.search reject negative top_k even for an empty store.",
    "Add VectorStore.remove_document(doc_id) returning the count removed. Keep embeddings aligned.",
    "Add an optional min_score filter to VectorStore.search, including the boundary.",
    "Add a UTF-8 BOM tolerant reader for document JSONL files.",
    "Add append=True to save_documents_jsonl while preserving overwrite as default.",
    "Add strict=True to cosine_similarity to reject dimension mismatch without changing default behaviour.",
    "Add unique=True to the sparse tokenize helper, preserving first occurrence and lowercasing.",
    "Add an optional limit parameter to reciprocal_rank_fusion, applied after sorting.",
]


def rejects(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("Expected ValueError")


def grade(i, root):
    sys.path[:0] = [str(root / "src"), str(root)]
    from rag_engine.bm25_search import tokenize
    from rag_engine.chunking import TextChunk
    from rag_engine.chunking import split_text_into_chunks as split
    from rag_engine.documents import Document
    from rag_engine.documents import load_documents_jsonl as load
    from rag_engine.documents import save_documents_jsonl as save
    from rag_engine.embeddings import HashEmbeddings, cosine_similarity
    from rag_engine.hybrid_search import reciprocal_rank_fusion as fuse
    from rag_engine.vector_store import VectorStore

    vs = VectorStore(HashEmbeddings())
    chunks = [
        TextChunk(str(n), str(n % 2), word)
        for n, word in enumerate(["sea", "rain", "sky"])
    ]
    if i == 1:
        for n in (0, -1):
            rejects(lambda: split("text", n, 0))
        assert split("a b", 1, 0) == ["a", "b"]
    if i == 2:
        for n in (-1, 2, 3):
            rejects(lambda: split("text", 2, n))
        assert split("a b c", 2, 1) == ["a b", "b c"]
    if i == 3:
        rejects(lambda: vs.search("sky", -1))
    if i == 4:
        vs.add_chunks(chunks)
        old = vs.vectors[1]
        assert (
            vs.remove_document("0") == 2
            and vs.chunks == chunks[1:2]
            and vs.vectors == [old]
        )
        assert vs.remove_document("0") == 0
    if i == 5:
        vs.add_chunks(chunks)
        s = vs.search("rain")[0]["score"]
        assert vs.search("rain", min_score=s)[0]["chunk"] == chunks[1]
        assert not vs.search("rain", min_score=s + 1)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "input.jsonl"
        save([Document("a")], p)
        if i == 6:
            p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())
            assert load(p)[0].text == "a"
        if i == 7:
            save([Document("b")], p, append=True)
            assert [x.text for x in load(p)] == ["a", "b"]
            save([Document("b")], p)
            assert len(load(p)) == 1
    if i == 8:
        rejects(lambda: cosine_similarity([1], [1, 0], strict=True))
        assert cosine_similarity([1], [1, 0]) == 0
    if i == 9:
        assert tokenize("A b a", unique=True) == ["a", "b"]
        assert tokenize("A a") == ["a", "a"]
    if i == 10:
        rows = [{"chunk": c} for c in chunks]
        assert fuse(rows, rows[::-1], limit=1) == fuse(rows, rows[::-1])[:1]
        assert fuse(rows, rows, limit=0) == []


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", type=int, choices=range(1, 11))
    p.add_argument("--grade", type=Path)
    a = p.parse_args()
    print(tasks[a.case - 1])
    if a.grade:
        if not __debug__:
            raise RuntimeError("Enable assertions")
        grade(a.case, a.grade.resolve())
        print("PASS")
