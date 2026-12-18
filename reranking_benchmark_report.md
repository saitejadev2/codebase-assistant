# Cross-encoder reranking evaluation

The run used the pinned MS MARCO MiniLM L6 cross-encoder, Jina dense embeddings, the current Qdrant hybrid retriever, and CPU inference with two PyTorch threads. Twelve questions and thirteen source chunks came from the existing labeled fixture. Two questions were unrelated. All configurations use final K=3, and reciprocal rank is measured within those three results.

| Method | Precision@3, all | Recall@3, answerable | MRR@3 | nDCG@3 | End-to-end median / p95 ms | Rerank median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.361 | 1.000 | 1.000 | 1.000 | 910 / 1196 | — |
| Hybrid RRF | 0.361 | 1.000 | 0.950 | 0.963 | 864 / 1095 | — |
| Rerank 10 | 0.333 | 0.950 | 0.833 | 0.852 | 1731 / 2065 | 857 / 998 |
| Rerank 20 | 0.333 | 0.950 | 0.817 | 0.844 | 1826 / 2103 | 906 / 1172 |
| Rerank 30 | 0.333 | 0.950 | 0.817 | 0.844 | 1826 / 2223 | 885 / 1270 |
| Rerank 50 | 0.333 | 0.950 | 0.817 | 0.844 | 1801 / 2101 | 921 / 1072 |
| Rerank 100 | 0.333 | 0.950 | 0.817 | 0.844 | 1842 / 2054 | 917 / 1161 |

Candidate recall was 1.0 for every requested candidate limit. Limits 20 through 100 evaluated the same thirteen candidates. The model lost relevant evidence during final selection despite having it in the candidate pool. The explicit-symbol policy preserved verified definition matches. Unrelated questions still returned candidates.

This fixture favors the existing dense and RRF paths over this reranker. Use the reranking endpoint for further experiments. Its initial candidate limit is 10, the best reranked configuration in this small run. Validate it against larger repositories before adopting a production candidate limit.

For thirteen pairs, batch size 1 took a median 764 ms and p95 959 ms. Batch size 8 took a median 792 ms and p95 819 ms. Each used one warm-up and three measured runs. Batch size 8 remains the initial setting for its lower observed tail latency. This small difference is sensitive to CPU scheduling and padding. GPU inference was not benchmarked.

Raw per-query and latency observations are in `reranking_benchmark.json` and `reranker_batch_benchmark.json`. End-to-end times add the measured hybrid retrieval latency to each reranking call. Measurements use a warm model and exclude model download time. Reproduce with `.venv\Scripts\python -m scripts.hybrid_evaluation --rerank` and the cache settings documented in `RERANKING.md`.
