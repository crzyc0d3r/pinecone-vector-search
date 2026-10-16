"""Exercise retrieval invariants and the cloud adapter without service calls."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from embeddings import LexicalEncoder
from main import parser, run
from stores import LocalVectorStore, PineconeVectorStore, Record


class LocalTests(unittest.TestCase):
    def test_default_demo_retrieves_bicycle_first(self):
        result = run(parser().parse_args([]))
        self.assertEqual(result["matches"][0]["id"], "bicycle")
        self.assertEqual(result["encoder"], "lexical")

    def test_known_euclidean_order_and_score(self):
        store = LocalVectorStore(2)
        store.upsert([Record("far", [3, 4], "far", "a"),
                      Record("near", [1, 0], "near", "a")])
        matches = store.query([0, 0])
        self.assertEqual([hit.id for hit in matches], ["near", "far"])
        self.assertEqual([hit.score for hit in matches], [-1, -25])

    def test_upsert_overwrites_and_copies_vector(self):
        store = LocalVectorStore(2)
        values = [1, 0]
        store.upsert([Record("id", values, "old", "a")])
        values[0] = 100
        self.assertEqual(store.query([1, 0])[0].score, 0)
        store.upsert([Record("id", [0, 1], "replacement", "b")])
        self.assertEqual(len(store.records), 1)
        self.assertEqual(store.query([0, 1])[0].text, "replacement")

    def test_filter_and_top_k(self):
        result = run(parser().parse_args(["--category", "technology", "--top-k", "1"]))
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(result["matches"][0]["category"], "technology")

    def test_invalid_batch_does_not_partially_write(self):
        store = LocalVectorStore(2)
        with self.assertRaises(ValueError):
            store.upsert([Record("ok", [1, 0], "ok", "a"),
                          Record("bad", [1], "bad", "a")])
        self.assertEqual(store.records, {})

    def test_dimension_nonfinite_and_top_k_validation(self):
        store = LocalVectorStore(2)
        for values in ([1], [float("nan"), 0], [float("inf"), 0]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                store.query(values)
        for count in (0, -1, True, 10001):
            with self.subTest(count=count), self.assertRaises(ValueError):
                store.query([1, 0], count)

    def test_lexical_normalization_and_oov_error(self):
        encoder = LexicalEncoder(["bicycle bicycle intervals", "swimming drills"])
        vector = encoder.encode(["BICYCLE bicycle intervals"])[0]
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in vector)), 1)
        self.assertEqual(len(vector), encoder.dimension)
        with self.assertRaises(ValueError):
            encoder.encode(["unseenword"])
        with self.assertRaises(ValueError):
            LexicalEncoder(["!!!"])


def fake_client(exists=True, dimension=2):
    client = MagicMock()
    client.indexes.exists.return_value = exists
    schema = {"fields": {"embedding": {
        "type": "dense_vector", "dimension": dimension, "metric": "euclidean"
    }}}
    client.indexes.describe.return_value = SimpleNamespace(
        schema=SimpleNamespace(to_dict=lambda: schema))
    return client


class CloudAdapterTests(unittest.TestCase):
    def test_new_index_uses_schema_and_managed_deployment(self):
        client = fake_client(exists=False)
        PineconeVectorStore(2, "test-index", "test-namespace", client=client)
        create = client.indexes.create.call_args.kwargs
        self.assertEqual(create["schema"]["fields"]["embedding"]["dimension"], 2)
        self.assertEqual(create["schema"]["fields"]["embedding"]["metric"], "euclidean")
        self.assertEqual(create["deployment"]["deployment_type"], "managed")
        self.assertEqual(create["timeout"], 120)

    def test_existing_incompatible_index_rejected_without_writes(self):
        client = fake_client(dimension=3)
        with self.assertRaisesRegex(ValueError, "matching Euclidean"):
            PineconeVectorStore(2, "test-index", "test-namespace", client=client)
        client.indexes.create.assert_not_called()
        client.index.assert_not_called()

    def test_upsert_and_query_pass_namespace_and_metadata_filter(self):
        client = fake_client()
        store = PineconeVectorStore(2, "test-index", "test-namespace", client=client)
        record = Record("record-1", [1, 0], "example text", "technology")
        store.upsert([record])
        client.index.return_value.documents.upsert.assert_called_once_with(
            namespace="test-namespace", documents=[{
                "_id": "record-1", "embedding": [1, 0], "text": "example text",
                "category": "technology"}])
        client.index.return_value.documents.search.return_value = SimpleNamespace(matches=[
            SimpleNamespace(id="record-1", score=1, text="example text", category="technology")
        ])
        fake_sdk = SimpleNamespace(DenseVectorQuery=lambda **kwargs: kwargs)
        with patch.dict("sys.modules", {"pinecone": fake_sdk}):
            matches = store.query([1, 0], top_k=1, category="technology")
        call = client.index.return_value.documents.search.call_args.kwargs
        self.assertEqual(call["filter"], {"category": {"$eq": "technology"}})
        self.assertEqual(call["score_by"], [{"field": "embedding", "values": [1, 0]}])
        self.assertEqual(matches[0].id, "record-1")

    def test_eventual_visibility_and_timeout(self):
        client = fake_client()
        store = PineconeVectorStore(2, "test-index", "test-namespace", client=client)
        records = [Record("id", [1, 0], "test", "a")]
        fetch = client.index.return_value.documents.fetch
        fetch.return_value = SimpleNamespace(documents={"id": SimpleNamespace(id="id")})
        store.wait_until_visible(records, timeout=0)
        fetch.return_value = SimpleNamespace(documents={})
        with self.assertRaises(TimeoutError):
            store.wait_until_visible(records, timeout=0)

    def test_cloud_dimension_validation_precedes_network_operation(self):
        client = fake_client()
        store = PineconeVectorStore(2, "test-index", "test-namespace", client=client)
        with self.assertRaises(ValueError):
            store.upsert([Record("bad", [1], "bad", "a")])
        client.index.return_value.documents.upsert.assert_not_called()


if __name__ == "__main__":
    unittest.main()
