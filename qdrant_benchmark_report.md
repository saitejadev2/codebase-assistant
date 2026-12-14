# Verified Docker HNSW benchmark

Qdrant 1.16.3 ran locally through Docker. All 6,000 synthetic 128-dimensional vectors were indexed, with a green collection and a 10 KiB full-scan threshold. All points matched the repository filter. Recall compares native approximate top-10 results against the existing NumPy exact implementation using identical cosine vectors and queries. Twenty queries were measured after a warm-up.

| m | ef_construct | hnsw_ef | ANN Recall@10 | Median ms | p95 ms |
|---:|---:|---:|---:|---:|---:|
| 8 | 64 | 16 | 0.200 | 11.80 | 27.10 |
| 8 | 64 | 64 | 0.530 | 10.61 | 19.14 |
| 8 | 64 | 128 | 0.710 | 9.25 | 30.48 |
| 16 | 100 | 16 | 0.430 | 8.52 | 12.40 |
| 16 | 100 | 64 | 0.765 | 8.70 | 9.49 |
| 16 | 100 | 128 | 0.935 | 8.68 | 10.80 |

Construction including upload took 6.15 seconds for m=8 and 5.89 seconds for m=16. Upload rates were 2,139 and 2,335 vectors/second respectively. The raw vector matrix occupied 3,072,000 bytes. Container memory and disk overhead were not measured. Timing includes HTTP transport and local container scheduling, and this short run has scheduling noise.

The separate Jina semantic experiment used 12 code chunks and ten manually labeled queries. Precision@3 across all queries was 0.333, and Recall@3 across answerable queries was 1.0. Exact semantic precision matched in every case. Both unrelated queries returned irrelevant hits without a threshold. The semantic fixture is small and may use direct scanning, so its scores do not establish HNSW recall.

The verified run uses the numeric loopback address to avoid a hostname fallback delay. Its raw observations are in `qdrant_benchmark_verified.json`. Reproduce with `.venv\Scripts\python -m scripts.qdrant_benchmark` after starting Compose and setting the Hugging Face model cache.
