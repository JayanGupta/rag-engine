# How a query travels

1. A local client starts a stdio server bound to a single directory. Each workspace has its own SQLite database, keyed by its canonical absolute path.
2. A worker walks approved roots, filters files and checks their metadata. It commits individual files as they become available. The first walk collects a manifest before indexing. Status distinguishes scanning, indexing, ready and retrying.
3. Python top-level definitions and Markdown headings guide splitting. Other text uses windows of up to 40 lines. PDF pages and notebook cells have separate anchors. Outputs are never executed. JSON and configuration are searched as text. No OCR.
4. SQLite FTS5 ranks token matches. The optional local BGE encoder adds dense passage candidates. Weighted reciprocal rank fusion combines lists using rank positions with a constant of 60. Semantic ranking scans stored vectors and is intended for small to medium projects.
5. Identical passages collapse. Before returning a hit, the engine checks the root and hashes the current file. Responses contain the section, starting line, reference, offset and next character position. An excerpt may start midway through a line. Use expand to request another slice.

## MCP interface

| Tool | Inputs | Returns |
| --- | --- | --- |
| search_workspace | query, budget, limit | ranked excerpts and index status |
| expand | ref, offset, budget | excerpt from the same chunk or an empty list |
| index_status | none | file counts and scan progress |

The default search allowance is 4096 units. Limits range from 256 to 32768. The engine counts the serialized JSON string including metadata. The client’s own wrapper, follow-up calls, prompts and completions are outside this allowance. Run `rag-engine tokens` once to cache the cl100k_base vocabulary. Otherwise the conservative fallback counts UTF-8 bytes. These counts do not predict a specific agent bill.

## Synchronisation

The server polls every three seconds after each pass and periodically rechecks hashes. A large scan or embedding batch can increase delay. Changed files can temporarily disappear from results. The index is a rebuildable cache. A ready text index can still be warming its optional vectors.
