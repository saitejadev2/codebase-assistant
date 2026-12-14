"""Verify native HNSW indexing and compare it with NumPy exact ranking."""

import json
import time
import uuid
import os
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np
from qdrant_client import models

from app.embeddings import EmbeddingModelInfo, get_embedding_pipeline
from app.qdrant_store import QdrantSettings, QdrantStore, point_id
from app.retrieval import VectorSnapshot, similarity_scores, top_k
from scripts.model_benchmark import dataset
from scripts.retrieval_evaluation import evaluate_ranking


def main():
    store = QdrantStore()
    rng = np.random.default_rng(42)
    n, dimensions, k = 6000, 128, 10
    matrix = rng.normal(size=(n, dimensions)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    queries = rng.normal(size=(20, dimensions)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    # Identical repository filter for the exact and ANN computations.
    filt = store.filter("synthetic")
    exact = [top_k(similarity_scores(matrix, query, "cosine"), "cosine", k) for query in queries]
    report = {"synthetic": [], "semantic": []}
    for m, ef_construct in [(8, 64), (16, 100)]:
        name = "benchmark_" + uuid.uuid4().hex
        started = time.perf_counter()
        try:
            store.call("create_collection", collection_name=name,
                       vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
                       hnsw_config=models.HnswConfigDiff(m=m, ef_construct=ef_construct, full_scan_threshold=10),
                       optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1, default_segment_number=1))
            store.call("create_payload_index", collection_name=name, field_name="repository_id",
                       field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
            upsert_started = time.perf_counter()
            for start in range(0, n, 256):
                store.call("upsert", collection_name=name, wait=True, points=[
                    models.PointStruct(id=i, vector=matrix[i].tolist(), payload={"repository_id": "synthetic"})
                    for i in range(start, min(start + 256, n))
                ])
            upsert_seconds = time.perf_counter() - upsert_started
            deadline = time.monotonic() + 180
            while True:
                info = store.call("get_collection", collection_name=name)
                if info.indexed_vectors_count >= n and info.status == models.CollectionStatus.GREEN:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"HNSW was not fully built: {info.indexed_vectors_count}/{n}")
                time.sleep(1)
            construction_seconds = time.perf_counter() - started
            for ef in [16, 64, 128]:
                recalls, timings = [], []
                store.call("query_points", collection_name=name, query=queries[0].tolist(), query_filter=filt,
                           limit=k, search_params=models.SearchParams(exact=False, hnsw_ef=ef))
                for query, expected in zip(queries, exact, strict=True):
                    begin = time.perf_counter()
                    result = store.call(
                        "query_points", collection_name=name, query=query.tolist(), query_filter=filt, limit=k,
                        search_params=models.SearchParams(exact=False, hnsw_ef=ef), with_payload=False,
                    )
                    timings.append((time.perf_counter() - begin) * 1000)
                    recalls.append(len({p.id for p in result.points} & set(expected.tolist())) / k)
                report["synthetic"].append({
                    "n": n, "dimensions": dimensions, "k": k, "m": m, "ef_construct": ef_construct,
                    "hnsw_ef": ef, "ann_recall_at_k": float(np.mean(recalls)),
                    "median_ms": median(timings), "p95_ms": float(np.percentile(timings, 95)),
                    "construction_seconds_including_upsert": construction_seconds,
                    "upsert_vectors_per_second": n / upsert_seconds,
                    "indexed_vectors_count": info.indexed_vectors_count, "full_scan_threshold": 10,
                    "raw_vector_bytes": matrix.nbytes,
                })
        finally:
            if store.call("collection_exists", collection_name=name):
                store.call("delete_collection", collection_name=name)
    pipeline = get_embedding_pipeline()
    chunks, cases = dataset()
    batch = pipeline.embed_chunks(chunks)
    if batch.failures:
        raise RuntimeError(str(batch.failures))
    records = batch.records
    semantic_store = QdrantStore(replace(store.settings, collection_prefix="benchmark_" + uuid.uuid4().hex,
                                         full_scan_threshold=10, indexing_threshold=1))
    snapshot = VectorSnapshot("benchmark", pipeline.info,
                              np.asarray([r.vector for r in records]), [r.chunk for r in records])
    name = semantic_store.collection(pipeline.info)
    try:
        semantic_store.upsert(snapshot)
        for category, question, relevant in cases:
            query = pipeline.embed_query(question)
            exact_scores = similarity_scores(snapshot.vectors, query.vector, "cosine")
            expected = top_k(exact_scores, "cosine", 3)
            result = semantic_store.search(snapshot, query, k=3)["result"]
            ranked = [hit.chunk.chunk_id for hit in result.hits]
            report["semantic"].append({
                "category": category, "precision_at_3": evaluate_ranking(ranked, relevant, 3)["precision_at_k"],
                "recall_at_3": evaluate_ranking(ranked, relevant, 3)["recall_at_k"],
                "exact_precision_at_3": evaluate_ranking(
                    [chunks[i].chunk_id for i in expected], relevant, 3
                )["precision_at_k"],
                "planner_may_scan_small_fixture": True,
            })
    finally:
        semantic_store.call("delete_collection", collection_name=name)
    Path(os.getenv("QDRANT_BENCHMARK_OUTPUT", "qdrant_benchmark.json")).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

