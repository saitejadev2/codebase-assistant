# Hybrid retrieval evaluation

The run used the pinned Jina model on CPU with two PyTorch threads and a local Docker Qdrant service. Thirteen chunks and twelve manually labeled questions came from the existing fixture plus an error-code function and an ambiguous-symbol question. Ten questions had relevant chunks and two were unrelated. Each configuration ran once per query after model warm-up. K was 3 and the RRF constant was 60.

| Retrieval | Precision@3, all queries | Recall@3, answerable | MRR, answerable | nDCG@3, answerable | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.361 | 1.000 | 1.000 | 1.000 | 516.50 | 595.21 |
| BM25 | 0.250 | 0.700 | 0.700 | 0.700 | 1.95 | 17.74 |
| Symbol | 0.083 | 0.200 | 0.200 | 0.200 | 1.52 | 1.90 |
| Dense + BM25 | 0.361 | 1.000 | 0.950 | 0.963 | 504.94 | 578.72 |
| Dense + BM25 + symbol | 0.361 | 1.000 | 0.950 | 0.963 | 490.73 | 550.44 |

Dense retrieval ranked the relevant chunk first for each answerable question in this fixture. Fusion retained recall but moved one relevant result below the first position. These observations favor dense retrieval on this fixture. They do not establish which method will work best on larger repositories.

Lexical retrieval found exact identifiers and the error code quickly. Symbol retrieval targets literal names and qualified names in questions and therefore matched fewer semantic questions. Both definitions named apply were retained for the ambiguous-symbol query.

Dense-containing methods returned candidates for unrelated questions. The fused score alone does not establish sufficient semantic evidence. No cosine or BM25 threshold was applied to this experiment.

Timings include query encoding for dense-containing methods. Differences among their medians can reflect CPU scheduling and run order. The small Qdrant fixture may use a direct scan. Full per-query observations are in `hybrid_benchmark.json`.

Reproduce with `.venv\Scripts\python -m scripts.hybrid_evaluation` using the setup in `HYBRID.md`.
