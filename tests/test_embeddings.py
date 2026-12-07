import hashlib
import math
import unittest
from dataclasses import replace

from app.chunking import chunk_source
from app.embeddings import EmbeddingPipeline, EmbeddingSettings, EmbeddingUnavailable, InvalidEmbeddingInput
from app.source import SourceFile


class ModelFixture:
    max_seq_length = 1024
    prompts = {
        "nl2code_query": "Find matching code:\n",
        "nl2code_document": "Candidate code:\n",
        "alternate_query": "Find a definition:\n",
    }

    def __init__(self):
        self.calls = []
        self.wrong_dimensions = False
        self.truncate = False
        self.failure_marker = None

    def get_sentence_embedding_dimension(self):
        return 3

    def tokenizer(self, text, *, truncation, add_special_tokens):
        if truncation or not add_special_tokens:
            raise AssertionError("Token validation must include special tokens without truncation")
        return {"input_ids": [0, *text.encode(), 1]}

    def tokenize(self, inputs):
        ids = [self.tokenizer(text.strip(), truncation=False, add_special_tokens=True)["input_ids"]
               for text in inputs]
        return {"input_ids": [item[:-1] if self.truncate else item for item in ids]}

    def encode(self, inputs, *, prompt_name, batch_size, normalize_embeddings, **kwargs):
        self.calls.append((inputs, prompt_name, batch_size, normalize_embeddings))
        if self.failure_marker and any(self.failure_marker in text for text in inputs):
            raise RuntimeError("fixture inference failure")
        return [[0.6, 0.8] if self.wrong_dimensions else [0.6, 0.8, 0.0] for _ in inputs]


def chunk_for(source, path="src/example.py"):
    file = SourceFile(
        repository_id="a" * 16, path=path, content=source, size_bytes=len(source.encode()),
    )
    return chunk_source(file).chunks[0]


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelFixture()
        self.settings = EmbeddingSettings(batch_size=2)
        self.pipeline = EmbeddingPipeline(self.model, self.settings, "test")
        self.chunk = chunk_for('def square(x):\n    """Return the square of x."""\n    return x * x\n')

    def test_single_chunk_preserves_metadata_and_enriches_prompt(self):
        result = self.pipeline.embed_chunks([self.chunk])
        self.assertFalse(result.failures)
        record = result.records[0]
        self.assertEqual(record.chunk, self.chunk)
        self.assertEqual(record.model.dimensions, self.model.get_sentence_embedding_dimension())
        self.assertAlmostEqual(math.hypot(*record.vector), 1.0)
        inputs, prompt, _, normalize = self.model.calls[0]
        self.assertEqual(prompt, "nl2code_document")
        self.assertTrue(normalize)
        self.assertIn("Docstring: Return the square of x.", inputs[0])
        self.assertIn("File: src/example.py", inputs[0])
        self.assertIn("Qualified symbol: square", inputs[0])
        self.assertNotIn(self.chunk.chunk_id, inputs[0])
        self.assertNotIn(self.chunk.content_hash, inputs[0])
        complete = self.model.prompts[prompt] + inputs[0]
        self.assertEqual(record.embedding_input_hash, hashlib.sha256(complete.encode()).hexdigest())
        self.assertEqual(record.token_count, len(complete.encode()) + 2)

    def test_batch_and_query_use_matching_model_and_retrieval_prompts(self):
        batch = self.pipeline.embed_chunks([self.chunk] * 5)
        self.assertEqual(len(batch.records), 5)
        self.assertEqual([len(call[0]) for call in self.model.calls], [2, 2, 1])
        self.assertTrue(all(call[2] == 2 for call in self.model.calls))
        query = self.pipeline.embed_query(" Return the square of a number ")
        self.assertEqual(self.model.calls[-1][0:2], (["Return the square of a number"], "nl2code_query"))
        self.assertEqual(query.model, batch.model)
        self.assertAlmostEqual(math.hypot(*query.vector), 1.0)

    def test_token_limit_includes_prompt_metadata_and_special_tokens(self):
        necessary = self.pipeline.embed_chunks([self.chunk]).records[0].token_count
        limited = EmbeddingPipeline(self.model, replace(self.settings, max_tokens=necessary - 1), "test")
        self.model.calls.clear()
        result = limited.embed_chunks([self.chunk])
        self.assertFalse(result.records)
        self.assertIn("tokens including its prompt", result.failures[0].error)
        self.assertEqual(self.model.calls, [])
        exact = EmbeddingPipeline(self.model, replace(self.settings, max_tokens=necessary), "test")
        self.assertEqual(len(exact.embed_chunks([self.chunk]).records), 1)
        with self.assertRaises(InvalidEmbeddingInput):
            limited.embed_query("word " * 400)
        self.model.truncate = True
        self.assertIn("truncated", exact.embed_chunks([self.chunk]).failures[0].error)

    def test_content_and_context_hashes_are_deterministic_and_model_versioned(self):
        other = chunk_for(self.chunk.source_code, "src/other.py")
        moved = self.chunk.model_copy(update={"start_line": 99, "end_line": 101})
        a, b, c = self.pipeline.embed_chunks([self.chunk, other, moved]).records
        self.assertEqual(a.source_content_hash, b.source_content_hash)
        self.assertNotEqual(a.embedding_input_hash, b.embedding_input_hash)
        self.assertEqual(a.embedding_input_hash, c.embedding_input_hash)
        self.assertEqual(a.cache_key, c.cache_key)
        for settings in (
            replace(self.settings, revision="b" * 40),
            replace(self.settings, query_prompt="alternate_query"),
        ):
            new = EmbeddingPipeline(self.model, settings, "test").embed_chunks([self.chunk]).records[0]
            self.assertEqual(new.embedding_input_hash, a.embedding_input_hash)
            self.assertNotEqual(new.cache_key, a.cache_key)

    def test_invalid_chunks_are_reported_without_losing_valid_results(self):
        invalid = self.chunk.model_copy(update={"content_hash": "wrong"})
        empty = self.chunk.model_copy(update={"source_code": " "})
        result = self.pipeline.embed_chunks([invalid, self.chunk, empty, None])
        self.assertEqual(len(result.records), 1)
        self.assertEqual([failure.input_index for failure in result.failures], [0, 2, 3])
        self.assertFalse(self.pipeline.embed_chunks([]).records)
        with self.assertRaises(InvalidEmbeddingInput):
            self.pipeline.embed_query(" \n ")

    def test_dimensions_and_inference_failures_are_checked(self):
        self.model.wrong_dimensions = True
        result = self.pipeline.embed_chunks([self.chunk])
        self.assertFalse(result.records)
        self.assertIn("dimension", result.failures[0].error)
        with self.assertRaises(EmbeddingUnavailable):
            self.pipeline.embed_query("square")
        self.model.wrong_dimensions = False
        self.model.failure_marker = "broken"
        bad = chunk_for("def broken():\n    pass\n")
        with self.assertLogs("app.embeddings", level="ERROR"):
            result = self.pipeline.embed_chunks([bad, self.chunk])
        self.assertEqual([record.chunk_id for record in result.records], [self.chunk.chunk_id])
        self.assertEqual(result.failures[0].chunk_id, bad.chunk_id)
