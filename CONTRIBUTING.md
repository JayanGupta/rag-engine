# Contributing to rag-engine

Start with a small reproducible case using only synthetic or redistributable content. Avoid private traces, machine paths and credentials. For ranking changes include a question, expected source and failure explanation. For parsers include malformed input and a source-location assertion.

    python -m pip install -e ".[dev]"
    python -m pytest
    mkdocs build --strict

Good first tasks include fenced Markdown heading handling, a new notebook fixture and a benchmark query where the expected answer spans files. Report measurable regressions as well as improvements.

Review the [release checklist](docs/operations.md) before distributing anything. Contributions intended for public release should wait for licence confirmation.
