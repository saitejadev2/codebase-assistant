# Cross-encoder reranking

Call `POST /repositories/{id}/rerank/search` after completing hybrid indexing. Use a body such as `{"query":"Where is read_json defined?","k":3,"candidate_limit":10,"rerank_timeout":15}`. It runs hybrid retrieval, RRF, candidate selection, pair scoring, and final top-K selection.

The default is [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), pinned to a checkpoint. Its Apache-2.0 model card describes English MS MARCO passage ranking. This small general-purpose baseline is evaluated here on source code and structural metadata. Its BERT configuration supports 512 combined query/document tokens including special tokens. The reranker validates each pair before inference and returns raw logits as ranking scores.

Set `RERANKER_MODEL`, `RERANKER_REVISION` (full SHA), `RERANKER_DEVICE` (cpu or cuda), `RERANKER_MAX_TOKENS` (512), and `RERANKER_BATCH_SIZE` (8). The model loads once per process. Compatible alternatives need a standard Sentence Transformers CrossEncoder with a BERT-style maximum-position configuration.

Reranking reuses the contextual embedding document format. It preserves all chunk metadata, original retrieval ranks and scores, symbol matches, RRF rank and score, cross-encoder score, and final rank. The request accepts the same metadata filters as hybrid search.

Verified exact symbol matches receive priority for definition-oriented queries containing phrases such as “where is”, “find”, “locate”, or “defined”. Explanatory questions reserve a result for a verified named definition. Duplicate symbol names remain candidates. The response reports the total verified match count, while candidate and final-result limits can cap how many appear.

Loading, validation, inference, and out-of-memory failures fall back to the original RRF ranking with an explicit degraded status and error. The timeout covers model loading and scoring, including lock waiting. A worker may finish after its deadline because Python cannot forcibly cancel model inference. An oversized pair triggers fallback rather than truncation. The app's current repository isolation and lack of user authorization also apply here.

## Evaluate

```powershell
$env:HF_HOME = Join-Path (Get-Location) '.venv\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
.venv\Scripts\python.exe -m scripts.hybrid_evaluation --rerank
```

Cache the reranker with online Hugging Face access before enabling offline mode. The run writes `reranking_benchmark.json` and `reranker_batch_benchmark.json`. It compares candidate limits 10, 20, 30, 50, and 100 with final K=3. MRR is evaluated within the final top three for every method. Limits above the fixture's 13 chunks do not increase actual candidates. The fixture is small, CPU-only measurements can vary by run order, and unrelated questions can still receive irrelevant results.
