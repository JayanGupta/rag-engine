<p align="center"><img src="docs/assets/cover.svg" alt="rag-engine — Local search for coding agents" width="100%"></p>

<p align="center"><b>Find the code, the test and the decision behind it.</b><br>
Local retrieval for Codex and Claude Code. No generation API key.</p>

<p align="center"><a href="#try-it">Quick start</a> · <a href="docs/architecture.md">Architecture</a> · <a href="docs/evaluation.md">Benchmarks</a> · <a href="docs/operations.md">Privacy</a> · <a href="CONTRIBUTING.md">Contribute</a></p>

## Try it

From a trusted checkout in a Python 3.12 virtual environment, install once. Use a dedicated environment without the unrelated PyPI distribution. Always install from this checkout with the trailing dot. **The PyPI package named rag-engine is unrelated.**

```sh
python -m pip install .
rag-engine search "reciprocal_rank_fusion" --root src
```

Look for `workspace/rag_engine/hybrid_search.py`. Now open your project directory and run:

```sh
rag-engine init
```

Review the prompts and restart your selected agent. Try asking it:

> Use search_workspace to find how dense and keyword rankings are merged. Show the source and test that prove it. Expand the evidence if needed.

<img src="docs/assets/demo.svg" width="100%" alt="Illustrative terminal sequence showing local search, a matching file and a follow-up expansion">

*Illustrative walkthrough. Your paths and coverage depend on the workspace.*

## From an edit to a citation

| When you… | The engine… |
| --- | --- |
| Start the local MCP server | Indexes files progressively and reports partial coverage |
| Attach a folder of design notes | Includes that folder only in the selected workspace |
| Ask about a symbol or decision | Ranks excerpts and returns file, page or cell references |
| Set a budget | Deduplicates text and provides a cursor for larger passages |
| Change a file | Checks retrieved content against disk and refreshes the index |

```mermaid
flowchart LR
    A[Code + local docs] --> B[File manifest]
    B --> C[SQLite FTS5]
    B --> D[Optional local embeddings]
    C --> E[Rank fusion]
    D --> E
    E --> F[Budgeted evidence]
    F --> G[MCP client]
```

## What we measured

On 30 labelled file lookups across two pinned Python projects, the expected file appeared in the first five results **30 times with lexical search** and **30 times with hybrid search**. A simple substring-count baseline found it 29 times.

| Mean reciprocal rank at 5 ↑ | Word counts | Lexical | Hybrid |
| --- | ---: | ---: | ---: |
| rag-engine | 0.672 | 0.933 | **0.967** |
| Click | 0.761 | 0.967 | **0.967** |

[Reproduce the experiment](docs/evaluation.md) · [Lexical results](benchmarks/results.json) · [Hybrid results](benchmarks/hybrid.json)

These are small retrieval experiments. Agent success and total token savings remain unmeasured. [Ten coding tasks](benchmarks/tasks.py) are ready for paired trials.

## Before connecting private code

Index data stays on disk locally. An agent may send returned snippets to its model provider. Review approved roots and ignore rules. Secret masking is best effort. [Read the limitations](docs/operations.md).

## Project status

Local development preview. Python and Markdown have structure-aware boundaries. Other code and configuration use text windows. Search supports text PDFs and notebook cell sources. The semantic backend is optional. No OCR, hosted service or embedded generative model.

[Setup guide](docs/index.md) · [Original Streamlit demo](LEGACY.md) · [Unreleased changes](CHANGELOG.md)

Licence selection is pending. Please confirm rights before redistribution.
