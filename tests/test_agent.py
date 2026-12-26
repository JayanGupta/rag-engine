import asyncio
import json
import sys
import time

import pytest

from rag_engine.cli import codex_config
from rag_engine.index import Index
from rag_engine.search import cost, encode, search


@pytest.fixture
def idx(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return Index(root, tmp_path / "store")


def test_workspace(idx, tmp_path):
    b = tmp_path / "b"
    b.mkdir()
    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "manual.md").write_text("oranges")
    other = Index(b, tmp_path / "store")
    idx.share(manual)
    idx.sync()
    other.sync()
    ref = search(idx, "oranges")["results"][0]["ref"]
    assert not search(other, "oranges")["results"]
    assert not search(other, ref=ref)["results"]
    idx.share(manual, True)
    assert not search(idx, ref=ref)["results"]


def test_changes(idx):
    p = idx.root / "a.py"
    p.write_text("alpha")
    idx.sync()
    ref = search(idx, "alpha")["results"][0]["ref"]
    p.write_text("betanew")
    assert not search(idx, ref=ref)["results"]
    idx.sync()
    p = p.rename(idx.root / "b.py")
    idx.sync()
    assert search(idx, "betanew")["results"][0]["path"] == "workspace/b.py"
    p.unlink()
    idx.sync()
    assert idx.status()["indexed"] == 0


def test_ignore(idx, tmp_path):
    for name in [".env", "ignore.txt", "secrets.json", "ok.ini"]:
        (idx.root / name).write_text(
            "api_key=privatevalue\nsensitive"
            if name != "ok.ini"
            else "api_key=privatevalue\nok"
        )
    (idx.root / ".gitignore").write_text("ignore.txt")
    outside = tmp_path / "unsafe.txt"
    outside.write_text("sensitive")
    try:
        (idx.root / "link.txt").symlink_to(outside)
    except OSError:
        pass
    idx.sync()
    assert not search(idx, "sensitive privatevalue")["results"]
    assert idx.status()["indexed"] == 1


def test_pdf_notebook(idx):
    from reportlab.pdfgen.canvas import Canvas

    c = Canvas(str(idx.root / "guide.pdf"))
    c.drawString(50, 50, "keyword")
    c.save()
    (idx.root / "data.ipynb").write_text(
        json.dumps({"cells": [{"source": ["modelname"], "outputs": ["donotindex"]}]})
    )
    (idx.root / "broken.ipynb").write_text("{")
    idx.sync()
    assert idx.status()["skipped"] == 1
    assert search(idx, "keyword")["results"][0]["section"] == "page 1"
    assert search(idx, "modelname")["results"][0]["section"] == "cell 1"
    assert not search(idx, "donotindex")["results"]


def test_budget(idx):
    for name in ["one.md", "two.md"]:
        (idx.root / name).write_text("needle " + ("hello 🌍\n" * 38), encoding="utf8")
    idx.sync()
    for budget in [256, 320, 512, 2048]:
        result = search(idx, "needle", budget)
        assert cost(encode(result)) <= budget
    assert len(result["results"]) == 1
    first = search(idx, "needle", 320)["results"][0]
    assert first["next"]
    assert search(idx, ref=first["ref"], offset=first["next"])["results"]


def test_setup(idx):
    codex_config(idx.root, ["python", "hello"])
    codex_config(idx.root, ["python", "hello"])
    with pytest.raises(ValueError):
        codex_config(idx.root, ["python", "world"])


def test_watch(idx):
    t = idx.watch(0.05)
    try:
        (idx.root / "m.md").write_text("steam")
        for _ in range(100):
            if search(idx, "steam")["results"]:
                break
            time.sleep(0.03)
        else:
            pytest.fail("no update")
    finally:
        idx.stop.set()
        t.join(1)


def test_protocol(idx, monkeypatch, tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    (idx.root / "a.md").write_text("apricot")

    async def smoke():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "rag_engine.cli", "serve", "--root", str(idx.root)],
            env={"RAG_ENGINE_HOME": str(tmp_path / "cache")},
        )
        async with stdio_client(params) as (r, w), ClientSession(r, w) as client:
            await client.initialize()
            assert len((await client.list_tools()).tools) == 3
            for _ in range(30):
                res = await client.call_tool("search_workspace", {"query": "apricot"})
                if json.loads(res.content[0].text)["results"]:
                    return
                await asyncio.sleep(0.1)
            pytest.fail("no evidence")

    asyncio.run(smoke())


def test_immediate_ignore_and_restart(idx):
    p = idx.root / "article.txt"
    p.write_text("capybara")
    idx.sync()
    assert search(idx, "capybara")["results"]
    (idx.root / ".gitignore").write_text("article.txt")
    assert not search(idx, "capybara")["results"]
    idx.sync()
    assert idx.status()["indexed"] == 0


def test_long_window(idx):
    p = idx.root / "source.md"
    p.write_text(("sample code " * 80) + " raremarker")
    idx.sync()
    result = search(idx, "raremarker", 320)
    assert "raremarker" in result["results"][0]["text"]
    assert cost(encode(result)) <= 320


def test_config_preserves_tables(idx):
    folder = idx.root / ".codex"
    folder.mkdir()
    config = folder / "config.toml"
    config.write_text('[mcp_servers.original]\ncommand = "example"\n')
    codex_config(idx.root, ["python", "-m", "rag_engine.cli"])
    assert "original" in config.read_text()
    assert "rag-engine" in config.read_text()
    assert "rag-engine" not in config.with_suffix(".toml.rag-backup").read_text()


def test_symbol_definition_before_import(idx):
    (idx.root / "a.py").write_text("from other import find_source")
    (idx.root / "other.py").write_text("def find_source():\n    return 1")
    idx.sync()
    assert search(idx, "find_source")["results"][0]["path"] == "workspace/other.py"
