# Reproducing the pilot

Run from the project checkout in a Python 3.12 environment. The two upstream checkouts are read as data. Keep credentials and private code out of them.

    git clone https://github.com/JayanGupta/rag-engine.git cases/original
    git -C cases/original checkout d54cb9c91bd3c05e40bb6487435852e3f7b44bd7
    git clone https://github.com/pallets/click.git cases/click
    git -C cases/click checkout 934813e4d421071a1b3db3973c02fe2721359a6e
    python -m pip install ".[dev,semantic]"
    rag-engine tokens
    python benchmarks/retrieval.py cases
    rag-engine model
    python benchmarks/retrieval.py cases --semantic

The runner verifies revisions and uses only src/rag_engine and src/click. The 30 hand-written English queries each name a single relevant source file. The simple comparator ranks files by summed substring counts. The engine returns up to five chunks, possibly from the same file. A hit means the target file appears at least once. MRR@5 averages reciprocal first-hit ranks with zero for misses.

| Method | Original hits | Original MRR | Click hits | Click MRR |
| --- | ---: | ---: | ---: | ---: |
| Word counts | 14/15 | .672 | 15/15 | .761 |
| FTS5 | 15/15 | .933 | 15/15 | .922 |
| FTS5 + BGE | 15/15 | .967 | 15/15 | .933 |

Windows, Python 3.12, cl100k_base, single runs. These small cases include identifier lookups and familiar repositories. They are not independent held-out data or evidence of changes in agent performance. Build timings exclude model acquisition. Re-run on unfamiliar projects before drawing broad conclusions.

## Paired coding trials

Use a disposable clean clone of the pinned original for each task and arm. Keep the grader outside the agent workspace. Print the same prompt in both arms with `python benchmarks/tasks.py 1` (repeat through 10). Set the same model version, effort, time limit, token limit, test permissions and initial context. Randomise which arm runs first. Enable only the additional MCP server in the treatment arm. Use a fresh session for every run.

Inspect changes before running any code in an isolated test environment. Use `python benchmarks/tasks.py 1 --grade PATH_TO_SOLUTION` with assertions enabled. Also run the original suite, accounting for the known BM25 baseline failure. A pass requires meeting the prompt and no new regressions. The grader is a spot check. Record whether the agent used search, completion, tool errors, cost and elapsed time. Repeat trials. Use the CSV header in benchmarks for exports. Input totals include cached tokens exactly once. Leave missing usage blank. Never infer agent savings from excerpt lengths. No paid trials have been run.

Use arms `baseline` and `engine`, with passed set to 0 or 1. Run `python benchmarks/compare.py benchmarks/runs.csv` to group matched runs by agent, revision and model. Missing token totals stay unknown. An empty array means no trials.
