# RAG validation results

The full test suite completed with 88 tests: 83 passed and 5 integration tests skipped. The RAG test module includes 12 passing deterministic tests and one opt-in live-provider test.

The three-example mock evaluation reused the existing factorial and JSON-reading fixtures plus an unrelated terrain-rendering question. Supporting source text is checked against each fixture. Evidence is supplied directly in this mode; it does not measure retrieval quality.

| Mock contract measurement | Observed result |
| --- | --- |
| Provider failures | 0 |
| Retrieval failures | 0 (fixture evidence supplied directly) |
| Schema/citation validation failures | 0 |
| Empty-evidence unrelated question | Abstained |

Measured latency and per-example context budgets are recorded in `rag_evaluation_mock.json`. Mock latency measures local orchestration and must not be used to predict model latency. Mock token usage is not provider usage.

The live evaluation returned `not_configured`, recorded in `rag_evaluation_live.json`. No generation model or credentials are configured. Actual answer correctness, faithfulness, relevance, completeness, citation correctness, real-model token usage, and end-to-end retrieval/generation performance remain unmeasured. The exported semantic metrics are null until human ratings are provided. No semantic quality claim is made from mock answers.

Reproduce with `.venv\Scripts\python -m unittest discover -s tests -q` and `.venv\Scripts\python -m scripts.rag_evaluation mock`. Configure the settings in `RAG.md` and run `live` for generation evaluation or `live --repository ID` for full API retrieval on a repository containing the fixture files. Review the generated examples and rerun with `--review PATH` to aggregate the human ratings.
