import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from app.chunking import chunk_source
from app.embeddings import EmbeddingModelInfo, EmbeddingRecord, EmbeddingVector
from app.retrieval import IncompatibleIndex, InvalidVectors, search_repository, similarity_scores, top_k
from app.source import SourceFile
from app.vector_store import SQLiteVectorStore
from scripts.retrieval_evaluation import evaluate_ranking


REPO = "a" * 16
OTHER = "b" * 16
MODEL = EmbeddingModelInfo(name="fixture", revision="test", dimensions=2, configuration_hash="v1", max_tokens=128)


def query_vector(vector):
    return EmbeddingVector(
        model=MODEL, vector=vector, token_count=2, embedding_input_hash="hash", cache_key="key",
    )


def record(repo_id, name, vector):
    code = f"def {name}():\n    return 1\n"
    chunk = chunk_source(SourceFile(
        repository_id=repo_id, path=f"{name}.py", content=code, size_bytes=len(code),
    )).chunks[0]
    return EmbeddingRecord(
        **query_vector(vector).model_dump(), chunk_id=chunk.chunk_id, symbol_id=chunk.symbol_id,
        repository_id=repo_id, source_content_hash=chunk.content_hash, chunk=chunk,
    )


class RetrievalTests(unittest.TestCase):
    def test_metrics(self):
        matrix = [[1, 0], [0, 2], [-1, 0]]
        np.testing.assert_allclose(similarity_scores(matrix, [2, 0], "cosine"), [1, 0, -1])
        np.testing.assert_allclose(similarity_scores(matrix, [2, 0], "dot"), [2, 0, -2])
        np.testing.assert_allclose(similarity_scores(matrix, [2, 0], "euclidean"), [1, np.sqrt(8), 3])

    def test_normalized_vectors_rank_equivalently(self):
        matrix = [[1, 0], [0.6, 0.8], [0, 1], [-1, 0]]
        for metric in ["cosine", "dot", "euclidean"]:
            np.testing.assert_array_equal(top_k(similarity_scores(matrix, [1, 0], metric), metric, 4), [0, 1, 2, 3])

    def test_thresholds_top_k_and_stable_ties(self):
        scores = np.array([0.2, 0.8, 0.8, 0.1])
        np.testing.assert_array_equal(top_k(scores, "cosine", 1), [1])
        np.testing.assert_array_equal(top_k(scores, "cosine", 4, 0.8), [1, 2])
        np.testing.assert_array_equal(top_k(scores, "euclidean", 4, 0.2), [3, 0])
        self.assertFalse(top_k(scores, "dot", 2, 1.0).size)

    def test_invalid_and_zero_vectors(self):
        for matrix, query in (
            ([[np.nan, 1]], [1, 0]), ([[1, 0]], [1]), ([[1, 0]], [0, 0]),
            ([[0, 0]], [1, 0]), ([[1], [0, 1]], [1, 0]), ([[1j, 1]], [1, 0]),
        ):
            with self.subTest(matrix=matrix, query=query), self.assertRaises(InvalidVectors):
                similarity_scores(matrix, query, "cosine")
        np.testing.assert_allclose(similarity_scores([[0, 0]], [1, 0], "dot"), [0])
        np.testing.assert_allclose(similarity_scores([[0, 0]], [1, 0], "euclidean"), [1])

    def test_refresh_rolls_back_and_retrieval_isolates_repositories(self):
        with tempfile.TemporaryDirectory() as temp:
            store = SQLiteVectorStore(Path(temp))
            pipeline = Mock(info=MODEL)
            pipeline.embed_query.return_value = query_vector([1, 0])
            best = record(REPO, "best", [1, 0])
            with store.replace(REPO, MODEL) as writer:
                writer.add(best)
                writer.add(record(REPO, "other", [0, 1]))
            with store.replace(OTHER, MODEL) as writer:
                writer.add(record(OTHER, "outside", [1, 0]))
            with self.assertRaises(InvalidVectors), store.replace(REPO, MODEL) as writer:
                writer.add(record(REPO, "invalid", [0, 0]))
            with self.assertRaises(InvalidVectors), store.replace(REPO, MODEL) as writer:
                writer.add(record(OTHER, "outside", [1, 0]))

            result = search_repository(REPO, "test", store, pipeline, k=1)
            self.assertEqual(result.metric, "cosine")
            self.assertEqual(result.searched_chunks, 2)
            self.assertEqual(result.hits[0].chunk, best.chunk)
            self.assertEqual(result.hits[0].score, 1)
            self.assertEqual(search_repository(REPO, "test", store, pipeline, threshold=1.1).reason, "below_threshold")
            self.assertEqual(search_repository(OTHER, "test", store, pipeline).searched_chunks, 1)
            pipeline.info = MODEL.model_copy(update={"configuration_hash": "v2"})
            with self.assertRaises(IncompatibleIndex):
                search_repository(REPO, "test", store, pipeline)

    def test_missing_and_empty_index_return_explicit_evidence_status(self):
        with tempfile.TemporaryDirectory() as temp:
            store = SQLiteVectorStore(Path(temp))
            pipeline = Mock(info=MODEL)
            result = search_repository(REPO, "query", store, pipeline)
            self.assertEqual((result.status, result.reason), ("insufficient_retrieval_evidence", "index_not_built"))
            with store.replace(REPO, MODEL):
                pass
            self.assertEqual(search_repository(REPO, "query", store, pipeline).reason, "empty_index")
            pipeline.embed_query.assert_not_called()

    def test_evaluation_metrics(self):
        metrics = evaluate_ranking(["x", "a", "z", "b"], {"a", "b", "c"}, 2)
        self.assertEqual(metrics, {"precision_at_k": 0.5, "recall_at_k": 1 / 3, "reciprocal_rank": 0.5})
        self.assertEqual(evaluate_ranking(["x", "a"], {"a"}, 1)["reciprocal_rank"], 0.5)
        self.assertIsNone(evaluate_ranking(["x"], set(), 3)["recall_at_k"])
        self.assertEqual(evaluate_ranking(["a"], {"a"}, 3)["precision_at_k"], 1 / 3)
