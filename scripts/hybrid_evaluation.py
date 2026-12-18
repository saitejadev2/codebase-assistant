"""Evaluate concurrent hybrid retrieval against manually labeled source chunks."""

import asyncio
import hashlib
import json
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path
from statistics import median, mean

import numpy as np

from app.chunking import chunk_source
from app.embeddings import get_embedding_pipeline
from app.hybrid import Candidate, HybridIndex, concurrent_search
from app.indexing import IndexedFile
from app.qdrant_store import QdrantStore
from app.retrieval import VectorSnapshot
from app.source import SourceFile
from app.symbols import extract_python_symbols
from scripts.model_benchmark import dataset, quality


async def evaluate(reranking=False):
    chunks, cases = dataset()
    code = 'def validateToken(value):\n    if not value:\n        raise ValueError("E_AUTH_401")\n    return value\n'
    extra = chunk_source(SourceFile(repository_id="benchmark", path="auth.py", content=code, size_bytes=len(code))).chunks
    chunks.extend(extra)
    cases.extend([
        ("error_code", "Where is E_AUTH_401 raised?", {extra[0].chunk_id}),
        ("ambiguous_symbol", "Where is apply defined?", {c.chunk_id for c in chunks if c.symbol_name == "apply"}),
    ])
    pipeline = get_embedding_pipeline()
    batch = pipeline.embed_chunks(chunks)
    if batch.failures:
        raise RuntimeError(str(batch.failures))
    snapshot = VectorSnapshot("benchmark", pipeline.info, np.array([r.vector for r in batch.records]), chunks)
    store = QdrantStore()
    store.settings = replace(store.settings, collection_prefix="hybrid_eval_" + uuid.uuid4().hex)
    files = []
    for path in sorted({chunk.file_path for chunk in chunks}):
        content = "".join(chunk.source_code for chunk in chunks if chunk.file_path == path)
        if not path.endswith(".py"):
            continue
        symbols, imports, error = extract_python_symbols(content)
        files.append(IndexedFile(
            path=path, content_hash=hashlib.sha256(content.encode()).hexdigest(), symbols=symbols,
            imports=imports, status="partial" if error else "parsed", error=error, indexed_at="evaluation",
        ))
    modes = {"dense": ["dense"], "bm25": ["bm25"], "symbol": ["symbol"],
             "dense_bm25": ["dense", "bm25"], "dense_bm25_symbol": ["dense", "bm25", "symbol"]}
    measured = {mode: [] for mode in modes}
    if reranking:
        from app.reranking import get_reranker, rerank
        runner = get_reranker()
        for limit in (10, 20, 30, 50, 100):
            measured[f"rerank_{limit}"] = []
        from app.reranking import Reranker
        from app.hybrid import fuse
        import time
        batch_measurements = []
        sample = fuse({"dense": [Candidate(chunk=chunk, score=1) for chunk in chunks]}, k=len(chunks))
        for size in (1, 8):
            scorer = Reranker(runner.model, replace(runner.settings, batch_size=size))
            scorer.score(cases[0][1], sample)
            timings = []
            for _ in range(3):
                started = time.perf_counter()
                scorer.score(cases[0][1], sample)
                timings.append((time.perf_counter() - started) * 1000)
            batch_measurements.append({"batch_size": size, "pairs": len(sample),
                                       "median_ms": median(timings),
                                       "p95_ms": float(np.percentile(timings, 95))})
        Path("reranker_batch_benchmark.json").write_text(json.dumps(batch_measurements, indent=2))
    try:
        store.upsert(snapshot)
        with tempfile.TemporaryDirectory() as temp:
            index = HybridIndex(Path(temp))
            index.refresh(snapshot, files)
            pipeline.embed_query("warmup")
            for category, query, relevant in cases:
                def dense():
                    hits = store.search(snapshot, pipeline.embed_query(query), k=30)["result"].hits
                    return [Candidate(chunk=hit.chunk, score=hit.score) for hit in hits]
                retrievers = {
                    "dense": dense, "bm25": lambda: index.retrieve(snapshot, query, "bm25"),
                    "symbol": lambda: index.retrieve(snapshot, query, "symbol"),
                }
                for mode, methods in modes.items():
                    result = await concurrent_search(
                        snapshot, query, {name: retrievers[name] for name in methods},
                        dict.fromkeys(methods, 30), dict.fromkeys(methods, 60), k=30,
                    )
                    if result.failures:
                        raise RuntimeError(str(result.failures))
                    metrics = quality([hit.chunk.chunk_id for hit in result.hits][:3] if reranking else
                                      [hit.chunk.chunk_id for hit in result.hits], relevant, 3)
                    measured[mode].append({
                        "category": category, "query": query, "relevant": len(relevant),
                        **metrics, "latency_ms": result.total_ms, "returned": len(result.hits),
                    })
                    if reranking and mode == "dense_bm25_symbol":
                        for limit in (10, 20, 30, 50, 100):
                            reranked = await rerank("benchmark", query, result, limit, k=3, timeout=120,
                                                   loader=lambda: runner)
                            if "reranker" in reranked.failures:
                                raise RuntimeError(str(reranked.failures))
                            ranking = [hit.chunk.chunk_id for hit in reranked.hits]
                            measured[f"rerank_{limit}"].append({
                                "category": category, "query": query, "relevant": len(relevant),
                                **quality(ranking, relevant, 3), "latency_ms": reranked.total_ms,
                                "reranking_ms": reranked.reranking_ms,
                                "model": reranked.model, "revision": reranked.revision,
                                "candidate_recall": len(
                                    {hit.chunk.chunk_id for hit in result.hits[:limit]} & relevant
                                ) / len(relevant) if relevant else None,
                                "actual_candidates": min(limit, len(result.hits)),
                                "returned": len(reranked.hits),
                            })
    finally:
        try:
            if store.call("collection_exists", collection_name=store.collection(pipeline.info)):
                store.call("delete_collection", collection_name=store.collection(pipeline.info))
        finally:
            store.client.close()
    report = {}
    for mode, rows in measured.items():
        positives = [row for row in rows if row["relevant"]]
        report[mode] = {
            "precision_at_3_all_queries": mean(row["precision_at_k"] for row in rows),
            "recall_at_3_answerable": mean(row["recall_at_k"] for row in positives),
            "mrr_answerable": mean(row["reciprocal_rank"] for row in positives),
            "ndcg_at_3_answerable": mean(row["ndcg_at_k"] for row in positives),
            "median_ms": median(row["latency_ms"] for row in rows),
            "p95_ms": float(np.percentile([row["latency_ms"] for row in rows], 95)),
            "cases": rows,
        }
        if mode.startswith("rerank"):
            report[mode]["candidate_recall"] = mean(row["candidate_recall"] for row in positives)
            report[mode]["reranking_median_ms"] = median(row["reranking_ms"] for row in rows)
            report[mode]["reranking_p95_ms"] = float(np.percentile([row["reranking_ms"] for row in rows], 95))
    output = "reranking_benchmark.json" if reranking else "hybrid_benchmark.json"
    Path(output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({mode: {key: value for key, value in data.items() if key != "cases"}
                      for mode, data in report.items()}, indent=2))


if __name__ == "__main__":
    import sys
    asyncio.run(evaluate(reranking="--rerank" in sys.argv))
