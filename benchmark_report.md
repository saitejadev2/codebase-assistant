# Embedding model benchmark

Device: cpu. Runtime: Windows-11-10.0.26300-SP0, Python 3.13.15, PyTorch 2.15.0+cpu, NumPy 2.5.5. 12 chunks. Warm-ups: 1. Repeats: 1.

## Candidate specifications

| Model | License | Documented language coverage | Dimensions | Documented limit | Input format |
|---|---|---|---:|---:|---|
| [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Apache-2.0 | English text | 384 | 256 | Same plain text format for query and document |
| [jinaai/jina-code-embeddings-0.5b](https://huggingface.co/jinaai/jina-code-embeddings-0.5b) | CC BY-NC 4.0 | 15+ programming languages | 896 | 32768 | nl2code_query and nl2code_document prompts; benchmark cap 8192 |

## Quality and latency

| Model | Input | K | Precision | Recall | MRR | Hit rate | nDCG | Load ms | Query median / p95 ms | Search median ms | Raw vector bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| minilm | source_only | 1 | 0.875 | 0.750 | 0.917 | 0.875 | 0.875 | 13248.6 | 25.73 / 31.05 | 0.311 | 18432 |
| minilm | source_only | 3 | 0.375 | 0.938 | 0.917 | 1.000 | 0.889 | 13248.6 | 25.73 / 31.05 | 0.311 | 18432 |
| minilm | source_only | 5 | 0.225 | 0.938 | 0.917 | 1.000 | 0.889 | 13248.6 | 25.73 / 31.05 | 0.311 | 18432 |
| minilm | contextual | 1 | 0.875 | 0.750 | 0.938 | 0.875 | 0.875 | 13248.6 | 25.64 / 30.67 | 0.278 | 18432 |
| minilm | contextual | 3 | 0.417 | 1.000 | 0.938 | 1.000 | 0.954 | 13248.6 | 25.64 / 30.67 | 0.278 | 18432 |
| minilm | contextual | 5 | 0.250 | 1.000 | 0.938 | 1.000 | 0.954 | 13248.6 | 25.64 / 30.67 | 0.278 | 18432 |
| jina | source_only | 1 | 0.875 | 0.750 | 0.938 | 0.875 | 0.875 | 3239.5 | 683.93 / 707.80 | 0.390 | 43008 |
| jina | source_only | 3 | 0.417 | 1.000 | 0.938 | 1.000 | 0.954 | 3239.5 | 683.93 / 707.80 | 0.390 | 43008 |
| jina | source_only | 5 | 0.250 | 1.000 | 0.938 | 1.000 | 0.954 | 3239.5 | 683.93 / 707.80 | 0.390 | 43008 |
| jina | contextual | 1 | 1.000 | 0.875 | 1.000 | 1.000 | 1.000 | 3239.5 | 428.71 / 434.57 | 0.204 | 43008 |
| jina | contextual | 3 | 0.417 | 1.000 | 1.000 | 1.000 | 1.000 | 3239.5 | 428.71 / 434.57 | 0.204 | 43008 |
| jina | contextual | 5 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 3239.5 | 428.71 / 434.57 | 0.204 | 43008 |

## Effect of context

- minilm at K=1 changed nDCG by +0.000.
- minilm at K=3 changed nDCG by +0.065.
- minilm at K=5 changed nDCG by +0.065.
- jina at K=1 changed nDCG by +0.125.
- jina at K=3 changed nDCG by +0.046.
- jina at K=5 changed nDCG by +0.046.

## Memory after loading

| Model | Process RSS MiB | CUDA peak MiB |
|---|---:|---:|
| minilm | 534.58 | None |
| jina | 2404.16 | None |

## Batch throughput and memory

| Model | Input | Batch | Documents | Documents/s | Process RSS MiB | CUDA peak MiB |
|---|---|---:|---:|---:|---:|---:|
| minilm | source_only | 1 | 16 | 19.44 | 553.08 | None |
| minilm | source_only | 8 | 16 | 16.26 | 577.41 | None |
| minilm | source_only | 16 | 16 | 14.59 | 597.25 | None |
| minilm | source_only | 32 | 32 | 14.89 | 669.09 | None |
| minilm | source_only | 64 | 64 | 14.37 | 720.2 | None |
| minilm | contextual | 1 | 16 | 19.11 | 708.31 | None |
| minilm | contextual | 8 | 16 | 14.03 | 593.47 | None |
| minilm | contextual | 16 | 16 | 12.36 | 619.07 | None |
| minilm | contextual | 32 | 32 | 12.98 | 653.55 | None |
| minilm | contextual | 64 | 64 | 12.74 | 764.8 | None |
| jina | source_only | 1 | 16 | 0.87 | 2404.26 | None |
| jina | source_only | 8 | 16 | 0.58 | 2454.27 | None |
| jina | source_only | 16 | 16 | 0.53 | 2507.12 | None |
| jina | source_only | 32 | 32 | 0.54 | 2624.3 | None |
| jina | source_only | 64 | 64 | 1.17 | 2760.5 | None |
| jina | contextual | 1 | 16 | 1.30 | 2375.38 | None |
| jina | contextual | 8 | 16 | 1.07 | 1745.73 | None |
| jina | contextual | 16 | 16 | 1.00 | 1816.23 | None |
| jina | contextual | 32 | 32 | 0.99 | 1748.77 | None |
| jina | contextual | 64 | 64 | 0.93 | 1959.28 | None |

## Thresholds on answerable and unrelated queries

| Model | Input | Minimum cosine | Unrelated abstention | Answerable hit rate at largest K |
|---|---|---:|---:|---:|
| minilm | source_only | None | 0.000 | 1.000 |
| minilm | source_only | 0.2 | 1.000 | 1.000 |
| minilm | source_only | 0.35 | 1.000 | 0.750 |
| minilm | source_only | 0.5 | 1.000 | 0.375 |
| minilm | contextual | None | 0.000 | 1.000 |
| minilm | contextual | 0.2 | 0.500 | 1.000 |
| minilm | contextual | 0.35 | 1.000 | 1.000 |
| minilm | contextual | 0.5 | 1.000 | 0.625 |
| jina | source_only | None | 0.000 | 1.000 |
| jina | source_only | 0.2 | 1.000 | 1.000 |
| jina | source_only | 0.35 | 1.000 | 0.875 |
| jina | source_only | 0.5 | 1.000 | 0.125 |
| jina | contextual | None | 0.000 | 1.000 |
| jina | contextual | 0.2 | 1.000 | 1.000 |
| jina | contextual | 0.35 | 1.000 | 1.000 |
| jina | contextual | 0.5 | 1.000 | 0.625 |

## Failed experiments

All requested experiments completed.

## Recommendation

On this fixture, use **jina / contextual**. Selection prioritizes nDCG and recall at K=5, then MRR, with median query latency as the final tie-breaker. This compares 4 completed configurations.

The corpus is a small manually labeled fixture with English questions and Python, JavaScript, and Go source. Quality metrics use answerable queries. MRR uses the full ranking. Threshold results use the same fixture and should be calibrated separately for other repositories.

Both candidates use normalized vectors and cosine similarity. MiniLM is an English semantic search baseline applied to code snippets as text. Jina is trained for natural language to code retrieval.

Raw storage counts float32 vectors only. RSS is point-in-time process memory on Windows and includes the runtime and model. CUDA memory is peak PyTorch allocated memory for the batch run. Load timings include weight loading and any checkpoint download needed for the run. Throughput includes preprocessing and vector validation. The workload is the same for both models at any given batch size and repeats fixture chunks to fill that batch.

## Reproduce

```powershell
$env:HF_HOME = Join-Path (Get-Location) '.venv\huggingface'
$env:OMP_NUM_THREADS = '2'
.venv\Scripts\python.exe -m scripts.model_benchmark
```
