import asyncio
import time
import unittest
from types import SimpleNamespace

from app.hybrid import Candidate, HybridResult, fuse
from app.reranking import Reranker, RerankerSettings, rerank
from test_retrieval import REPO, OTHER, record


class Runner:
    settings = RerankerSettings()

    def score(self, query, hits):
        return list(range(len(hits)))


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.a = record(REPO, "first", [1, 0]).chunk
        self.b = record(REPO, "second", [0, 1]).chunk
        self.hybrid = HybridResult(status="ok", failures={}, total_ms=2, hits=fuse(
            {"dense": [Candidate(chunk=self.a, score=.8), Candidate(chunk=self.b, score=.5)]}
        ))

    def run_rank(self, query="explain code", **kwargs):
        return asyncio.run(rerank(REPO, query, self.hybrid, loader=lambda: Runner(), **kwargs))

    def test_order_metadata_and_raw_scores(self):
        result = self.run_rank()
        self.assertEqual([hit.chunk for hit in result.hits], [self.b, self.a])
        self.assertEqual(result.hits[0].rrf_rank, 2)
        self.assertEqual(result.hits[0].scores["dense"], .5)
        self.assertEqual(result.hits[0].cross_encoder_score, 1)

    def test_exact_definition_and_explanation_preserve_verified_match(self):
        self.hybrid.hits[0].symbol_matches = ["first"]
        self.assertEqual(self.run_rank("Where is first defined?", k=1).hits[0].chunk, self.a)
        self.assertEqual(self.run_rank("Explain first with examples", k=1).hits[0].chunk, self.a)
        self.assertEqual(self.run_rank("Explain firstish", k=1).hits[0].chunk, self.b)

    def test_failure_timeout_and_empty_fallback(self):
        def failure():
            raise RuntimeError("out of memory")
        for loader in (failure, lambda: (time.sleep(.03), Runner())[1]):
            with self.assertLogs("app.reranking", level="WARNING"):
                result = asyncio.run(rerank(REPO, "q", self.hybrid, timeout=.001, loader=loader))
            self.assertEqual(result.status, "degraded")
            self.assertEqual(result.hits[0].chunk, self.a)
            self.assertIsNone(result.hits[0].cross_encoder_score)
        self.hybrid.hits = []
        self.assertEqual(self.run_rank().status, "insufficient_retrieval_evidence")

    def test_duplicates_and_repository_validation(self):
        self.hybrid.hits.append(self.hybrid.hits[0])
        self.assertEqual(len(self.run_rank().hits), 2)
        self.hybrid.hits[0].chunk = record(OTHER, "outside", [1, 0]).chunk
        with self.assertRaises(ValueError):
            self.run_rank()

    def test_ambiguous_verified_symbols_remain_available(self):
        other = self.a.model_copy(update={"chunk_id": "other", "file_path": "other.py"})
        self.hybrid.hits[0].symbol_matches = ["first"]
        copied = self.hybrid.hits[0].model_copy(update={"chunk": other})
        self.hybrid.hits.append(copied)
        result = self.run_rank("Find first", k=3)
        self.assertEqual(result.verified_symbol_matches, 2)
        self.assertEqual({hit.chunk.chunk_id for hit in result.hits[:2]}, {self.a.chunk_id, "other"})

    def test_pair_construction_batch_and_token_budget(self):
        import numpy as np
        class Model:
            model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))
            def __init__(self):
                self.tokenizer = self
                self.model_max_length = 512
                self.length = 20
                self.pairs = []
            def __call__(self, query, document, **kwargs):
                assert kwargs["truncation"] is False
                return {"input_ids": list(range(self.length))}
            def predict(self, pairs, **kwargs):
                self.pairs = pairs
                assert kwargs["batch_size"] == 8
                return np.array([.2, -.5])
        model = Model()
        runner = Reranker(model, RerankerSettings())
        self.assertEqual(runner.score("query", self.hybrid.hits), [.2, -.5])
        self.assertIn(self.a.source_code.strip(), model.pairs[0][1])
        self.assertIn(self.a.file_path, model.pairs[0][1])
        model.length = 513
        with self.assertRaises(ValueError):
            runner.score("query", self.hybrid.hits)
