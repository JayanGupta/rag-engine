# Local operation

Use trusted directories only. Review files before attaching them. Local storage does not prevent a client from forwarding excerpts to a model provider. The engine neither asks for an LLM key nor logs query content by default.

- Excludes dotfiles, common build folders, linked paths, unsupported formats, files over 4 MiB and patterns from local .gitignore files. Ignore handling is conservative and does not implement every Git rule.
- Basic redaction can miss sensitive values. Keep proprietary files, secrets and untrusted PDFs outside searchable folders. Text lines over 2000 characters are clipped. The PDF reader is not a sandbox.
- Index data is plaintext under ~/.rag-engine by default. Set RAG_ENGINE_HOME to a private directory outside indexed roots. Restrict access using OS permissions. Backups and deleted SQLite pages may retain text.
- Empty results can mean a small budget, stale data or an incomplete scan. Inspect index_status, increase the budget and check ignored files. If SQLite lacks FTS5, use a Python build supporting it.
- To rebuild a damaged cache, stop attached clients, rename the affected workspace cache directory as a backup, run index again and reattach approved folders. Do not delete source files.
- For rollback remove only the rag-engine entry in .codex/config.toml, or compare with .toml.rag-backup. For Claude run `claude mcp remove --scope local rag-engine` in the project. Uninstall via `python -m pip uninstall jayan-gupta-rag-engine`. Cached data remains until separately removed.

## Maintainer release checklist

Confirm redistribution rights and select a licence. Verify the candidate distribution name on both package registries. The existing PyPI rag-engine distribution belongs to a different author. Never publish using its name. Check CI, build with python -m build and inspect the wheel and source archive. Test a clean install from TestPyPI before approving a tagged release. Retain the prior wheel and document any migration. Release publication and external outreach are separate decisions.
