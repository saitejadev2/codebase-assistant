import os
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
from qdrant_client import QdrantClient, models

from app.qdrant_store import QdrantSettings, QdrantStore, QdrantUnavailable, point_id
from app.retrieval import IncompatibleIndex, InvalidVectors, VectorSnapshot
from test_retrieval import MODEL, REPO, OTHER, query_vector, record


class QdrantTests(unittest.TestCase):
    def setUp(self):
        self.store = QdrantStore(client=QdrantClient(":memory:"))
        self.addCleanup(self.store.client.close)
        self.chunks = [record(REPO, "first", [1, 0]).chunk, record(REPO, "second", [0, 1]).chunk]
        self.snapshot = VectorSnapshot(REPO, MODEL, np.eye(2, dtype=np.float32), self.chunks)

    def test_upsert_retrieve_filter_delete_and_stale_versions(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.store.upsert(self.snapshot)
            self.store.upsert(self.snapshot)
        name = self.store.collection(MODEL)
        self.assertEqual(self.store.client.count(name, exact=True).count, 2)
        result = self.store.search(self.snapshot, query_vector([1, 0]), k=1)
        self.assertEqual(result["result"].hits[0].chunk, self.chunks[0])
        result = self.store.search(self.snapshot, query_vector([1, 0]), k=2, threshold=0.5,
                                   file_path=self.chunks[1].file_path)
        self.assertFalse(result["result"].hits)
        other = VectorSnapshot(OTHER, MODEL, np.array([[1, 0]], dtype=np.float32),
                               [record(OTHER, "outside", [1, 0]).chunk])
        self.store.upsert(other)
        self.assertEqual(len(self.store.search(self.snapshot, query_vector([1, 0]), k=10)["result"].hits), 2)
        self.store.client.set_payload(name, {"chunk_version": "stale"},
                                      points=[point_id(REPO, self.chunks[0].chunk_id)])
        self.assertEqual(self.store.audit(self.snapshot)["stale"], [self.chunks[0].chunk_id])
        self.assertTrue(self.store.search(self.snapshot, query_vector([1, 0]))["stale_point_ids"])
        self.store.reconcile(self.snapshot)
        self.assertTrue(self.store.audit(self.snapshot)["ready"])
        self.store.delete(MODEL, REPO, [self.chunks[0].chunk_id])
        self.assertEqual(self.store.audit(self.snapshot)["missing"], [self.chunks[0].chunk_id])
        self.store.delete_repository(MODEL, REPO)
        self.assertFalse(self.store.search(self.snapshot, query_vector([1, 0]))["result"].hits)
        self.assertEqual(self.store.client.count(name, exact=True).count, 1)

    def test_incompatible_and_invalid(self):
        name = self.store.collection(MODEL)
        self.store.client.create_collection(name, vectors_config=models.VectorParams(size=3, distance=models.Distance.DOT))
        with self.assertRaises(IncompatibleIndex):
            self.store.ensure_collection(MODEL)
        self.store.client.delete_collection(name)
        with self.assertRaises(InvalidVectors):
            self.store.upsert(replace(self.snapshot, vectors=np.zeros((2, 3))))
        self.assertNotEqual(name, self.store.collection(MODEL.model_copy(update={"configuration_hash": "changed"})))

    def test_bounded_retries(self):
        client = Mock()
        client.info.side_effect = ConnectionError("offline")
        store = QdrantStore(QdrantSettings(retries=2), client)
        with patch("app.qdrant_store.time.sleep") as sleep, self.assertRaises(QdrantUnavailable):
            store.health()
        self.assertEqual(client.info.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_ann_recall_matches_exact_for_small_fixture(self):
        from app.retrieval import similarity_scores, top_k
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.store.upsert(self.snapshot)
        expected = top_k(similarity_scores(self.snapshot.vectors, [1, 0], "cosine"), "cosine", 1)
        for exact in (True, False):
            actual = self.store.search(self.snapshot, query_vector([1, 0]), k=1, exact=exact)
            self.assertEqual(actual["result"].hits[0].chunk.chunk_id,
                             self.snapshot.chunks[int(expected[0])].chunk_id)


@unittest.skipUnless(os.getenv("QDRANT_INTEGRATION") == "1", "Requires Docker Qdrant")
class QdrantServerTests(QdrantTests):
    def setUp(self):
        import uuid
        self.store = QdrantStore(QdrantSettings(collection_prefix="test_" + uuid.uuid4().hex))
        self.addCleanup(self.store.client.close)
        self.chunks = [record(REPO, "first", [1, 0]).chunk, record(REPO, "second", [0, 1]).chunk]
        self.snapshot = VectorSnapshot(REPO, MODEL, np.eye(2, dtype=np.float32), self.chunks)
        self.addCleanup(lambda: self.store.client.delete_collection(self.store.collection(MODEL))
                        if self.store.client.collection_exists(self.store.collection(MODEL)) else None)
