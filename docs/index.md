![rag-engine local retrieval](assets/cover.svg)

# Find a definition and the decision behind it

Install from a trusted checkout in an active Python 3.12 virtual environment. Keep the environment installed while the agent uses it.

    python -m pip install .
    rag-engine search "reciprocal_rank_fusion" --root src

From a project root, run `rag-engine init`. Review each prompt. Choose only the clients you want to connect. Restart the client in that project and ask it to use search_workspace to find the definition and tests of reciprocal_rank_fusion. Compare the citations to the files.

## Codex

Setup adds a stdio entry to .codex/config.toml for a [trusted project](https://developers.openai.com/codex/mcp/). Check the diff before committing any settings. Paths are machine-specific. If there is a conflicting entry, setup stops rather than overwriting it.

## Claude Code

Setup uses [Claude Code local scope](https://code.claude.com/docs/en/mcp) for the current project. If the executable is missing, install the client separately. To configure either client manually, launch `rag-engine serve --root ABSOLUTE_PROJECT_PATH` as a stdio MCP server. Use absolute paths to the executable and project.

## Knowledge folders

    rag-engine attach ../manuals
    rag-engine search "embedding model" --budget 2048
    rag-engine detach ../manuals

Run these from the same project. Detaching removes that workspace’s copy of the searchable entries. It cannot retract previously returned text.

## Optional semantic retrieval

    python -m pip install ".[semantic]"
    rag-engine model
    rag-engine index --semantic
    rag-engine search "how do I combine rankings" --semantic

The model command downloads [BGE small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) through FastEmbed. Check its licence, disk requirements and network policy before downloading. Use `init --semantic` for new agent registrations. For offline use keep the model cache and set HF_HUB_OFFLINE=1. Default lexical search needs no model or provider key.
