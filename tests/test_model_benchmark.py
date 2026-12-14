import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from app.embeddings import EmbeddingPipeline, EmbeddingSettings, EmbeddingUnavailable
from scripts.model_benchmark import dataset, quality, recommendation, run_candidate
from test_embeddings import ModelFixture, chunk_for


class BenchmarkTests(unittest.TestCase):
    def test_dataset_resolves_hand_labels_with_cross_language_and_negative_queries(self):
        chunks, cases = dataset()
        paths = {chunk.chunk_id: chunk.file_path for chunk in chunks}
        self.assertEqual(sum(not relevant for _, _, relevant in cases), 2)
        relevant = next(labels for category, _, labels in cases if category == "cross_language")
        self.assertEqual({paths[key] for key in relevant}, {"dedupe.js", "unique.go"})

    def test_binary_ndcg_and_hit_rate(self):
        result = quality(["noise", "yes", "later"], {"yes", "later"}, 2)
        self.assertEqual(result["hit_rate_at_k"], 1)
        self.assertEqual(result["reciprocal_rank"], 0.5)
        self.assertAlmostEqual(result["ndcg_at_k"], 1 / (1 + 1.584962500721156))
        self.assertIsNone(quality(["noise"], set(), 1)["ndcg_at_k"])

    def test_context_experiment_uses_distinct_hashes_and_same_chunks(self):
        base = EmbeddingPipeline(ModelFixture(), EmbeddingSettings(), "test")
        chunk = chunk_for("def example():\n    return 1\n")
        contextual = base.embed_chunks([chunk]).records[0]
        source = base.with_settings(batch_size=8, preprocessing="source_only")
        plain = source.embed_chunks([chunk]).records[0]
        self.assertEqual(contextual.chunk_id, plain.chunk_id)
        self.assertNotEqual(contextual.embedding_input_hash, plain.embedding_input_hash)
        self.assertNotEqual(contextual.model.configuration_hash, plain.model.configuration_hash)
        self.assertEqual(source.info.preprocessing, "source_only")
        self.assertEqual(base.with_settings(batch_size=32, preprocessing="contextual").info, base.info)

    def test_plain_model_uses_explicit_empty_prompt_and_never_inherits_default(self):
        class NoPromptModel(ModelFixture):
            prompts = {}

            def encode(self, inputs, *, prompt, **kwargs):
                self.calls.append(prompt)
                return [[0.6, 0.8, 0.0] for _ in inputs]

        model = NoPromptModel()
        settings = replace(EmbeddingSettings(), query_prompt="", document_prompt="")
        pipeline = EmbeddingPipeline(model, settings, "test")
        pipeline.embed_query("query")
        self.assertEqual(model.calls, [""])

    def test_strict_mode_reports_model_failure_without_retrying_smaller_batches(self):
        model = ModelFixture()
        model.failure_marker = "example"
        pipeline = EmbeddingPipeline(model, EmbeddingSettings(batch_size=2), "test")
        chunk = chunk_for("def example():\n    return 1\n")
        with self.assertRaises(EmbeddingUnavailable):
            pipeline.embed_chunks([chunk, chunk], retry_batches=False)
        self.assertEqual(len(model.calls), 1)

    def test_failed_candidate_is_recorded_and_excluded_from_selection(self):
        with patch("scripts.model_benchmark.get_embedding_pipeline", side_effect=RuntimeError("out of memory")):
            failed = run_candidate("minilm", [], [], SimpleNamespace(device="cpu"))
        self.assertEqual(failed["failures"], [{"stage": "load", "error": "out of memory"}])
        self.assertIsNone(recommendation([failed], 3))
