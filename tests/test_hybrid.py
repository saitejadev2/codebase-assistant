import asyncio
import tempfile
import time
import unittest
from pathlib import Path

from app.hybrid import Candidate, HybridIndex, code_tokens, concurrent_search, fuse
from test_retrieval import MODEL, REPO, OTHER, record
from app.retrieval import VectorSnapshot
import numpy as np


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.a = record(REPO, "parseHTTPResponse", [1, 0]).chunk
        self.b = record(REPO, "read_json", [0, 1]).chunk
        self.snapshot = VectorSnapshot(REPO, MODEL, np.eye(2), [self.a, self.b])

    def test_identifier_tokens(self):
        tokens = code_tokens("parseHTTPResponse read_json E_AUTH_401 src/auth.py A.method ->")
        for token in ["parseHTTPResponse", "HTTP", "Response", "parse", "read_json", "read",
                      "json", "E_AUTH_401", "401", "src/auth.py", "A.method", "->"]:
            self.assertIn(token, tokens)

    def test_rrf_duplicates_and_missing(self):
        a, b = Candidate(chunk=self.a, score=.9), Candidate(chunk=self.b, score=8)
        result = fuse({"dense": [a, a, b], "bm25": [b]}, 3, 60)
        self.assertEqual(result[0].chunk, self.b)
        self.assertAlmostEqual(result[0].rrf_score, 1 / 62 + 1 / 61)
        self.assertEqual(result[0].ranks, {"bm25": 1, "dense": 2})
        self.assertEqual(len(result), 2)

    def test_bm25_replacement_empty_and_staleness(self):
        with tempfile.TemporaryDirectory() as temp:
            index = HybridIndex(Path(temp))
            index.refresh(self.snapshot, [])
            result = index.retrieve(self.snapshot, "parseHTTPResponse", "bm25")
            self.assertEqual(result[0].chunk, self.a)
            self.assertGreater(result[0].score, 0)
            self.assertFalse(index.retrieve(self.snapshot, "ZZZUNSEEN", "bm25"))
            self.assertFalse(index.retrieve(self.snapshot, "parseHTTPResponse", "bm25", file_path="elsewhere"))
            changed = VectorSnapshot(REPO, MODEL, np.eye(1, 2), [self.b])
            with self.assertRaises(ValueError):
                index.retrieve(changed, "read", "bm25")
            index.refresh(changed, [])
            self.assertFalse(index.retrieve(changed, "parseHTTPResponse", "bm25"))
            with self.assertRaises(ValueError):
                index.retrieve(VectorSnapshot(OTHER, MODEL, np.eye(1, 2), [self.b]), "read", "bm25")

    def test_symbol_table_mapping_preserves_duplicates(self):
        from app.indexing import IndexedFile
        from app.symbols import extract_python_symbols
        import hashlib
        duplicate = record(REPO, "read_json", [1, 0]).chunk.model_copy(update={"file_path": "another.py",
                                                                            "chunk_id": "duplicate"})
        self.snapshot.chunks.append(duplicate)
        files = []
        for chunk in self.snapshot.chunks:
            symbols, imports, _ = extract_python_symbols(chunk.source_code)
            files.append(IndexedFile(path=chunk.file_path, content_hash=hashlib.sha256(chunk.source_code.encode()).hexdigest(),
                                     status="parsed", error=None, symbols=symbols, imports=imports, indexed_at="now"))
        with tempfile.TemporaryDirectory() as temp:
            index = HybridIndex(Path(temp))
            index.refresh(self.snapshot, files)
            matches = index.retrieve(self.snapshot, "Where is read_json?", "symbol")
            self.assertEqual({item.chunk.chunk_id for item in matches}, {self.b.chunk_id, "duplicate"})
            constrained = index.retrieve(self.snapshot, "read_json", "symbol", file_path="another.py")
            self.assertEqual([item.chunk.chunk_id for item in constrained], ["duplicate"])
            self.assertFalse(index.retrieve(self.snapshot, "read_jso", "symbol"))

    def test_concurrency_failure_stale_and_timeout(self):
        def delayed():
            time.sleep(.05)
            return [Candidate(chunk=self.a, score=1)]
        def broken():
            raise RuntimeError("offline")
        async def run():
            result = await concurrent_search(self.snapshot, "q", {"dense": delayed, "bm25": delayed, "symbol": broken},
                                             dict.fromkeys(["dense", "bm25", "symbol"], 5),
                                             dict.fromkeys(["dense", "bm25", "symbol"], 1))
            self.assertEqual(len(result.hits), 1)
            self.assertIn("symbol", result.failures)
            self.assertLess(result.total_ms, 95)
            result = await concurrent_search(self.snapshot, "q", {"dense": delayed}, {"dense": 5}, {"dense": .001})
            self.assertIn("dense", result.failures)
            wrong = Candidate(chunk=record(OTHER, "outside", [1, 0]).chunk, score=1)
            result = await concurrent_search(self.snapshot, "q", {"dense": lambda: [wrong]}, {"dense": 5}, {"dense": 1})
            self.assertEqual(result.status, "insufficient_retrieval_evidence")
            self.assertIn("dense", result.failures)
        asyncio.run(run())
