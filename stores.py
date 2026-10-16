"""Exact local vector search and an optional Pinecone document adapter."""

from dataclasses import dataclass
import math
import time
from typing import Any


@dataclass(frozen=True)
class Record:
    id: str
    values: list[float]
    text: str
    category: str


@dataclass(frozen=True)
class Match:
    id: str
    score: float
    text: str
    category: str


def validate_vector(values: list[float], dimension: int) -> None:
    if len(values) != dimension:
        raise ValueError(f"Expected {dimension} dimensions, received {len(values)}.")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise ValueError("Vectors must contain only finite numbers.")


def validate_top_k(top_k: int) -> None:
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 10000:
        raise ValueError("top_k must be an integer between 1 and 10000.")


class LocalVectorStore:
    """An in-memory exact search baseline, rather than an approximate index."""

    def __init__(self, dimension: int):
        if not isinstance(dimension, int) or dimension < 1:
            raise ValueError("dimension must be a positive integer.")
        self.dimension = dimension
        self.records: dict[str, Record] = {}

    def upsert(self, records: list[Record]) -> None:
        for record in records:
            if not record.id:
                raise ValueError("A record must have a nonempty ID.")
            validate_vector(record.values, self.dimension)
        for record in records:
            self.records[record.id] = Record(
                record.id, list(record.values), record.text, record.category
            )

    def query(self, values: list[float], top_k: int = 3,
              category: str | None = None) -> list[Match]:
        validate_vector(values, self.dimension)
        validate_top_k(top_k)
        matches = [
            Match(record.id, -sum((a - b) ** 2 for a, b in zip(values, record.values)),
                  record.text, record.category)
            for record in self.records.values()
            if category is None or record.category == category
        ]
        return sorted(matches, key=lambda match: (-match.score, match.id))[:top_k]

    def close(self) -> None:
        pass


def _mapping(value: Any) -> dict:
    """Serialize an SDK IndexSchema, preserving its tagged field types."""
    return value if isinstance(value, dict) else value.to_dict()


class PineconeVectorStore:
    """Pinecone SDK v10 schema/document API with caller-supplied embeddings."""

    def __init__(self, dimension: int, index_name: str, namespace: str,
                 cloud: str = "aws", region: str = "us-east-1", *, client=None):
        if dimension < 1:
            raise ValueError("dimension must be positive.")
        if not namespace:
            raise ValueError("namespace must be nonempty.")
        if client is None:
            from pinecone import Pinecone
            client = Pinecone()
        self.client = client
        self.dimension = dimension
        self.namespace = namespace
        if not client.indexes.exists(index_name):
            client.indexes.create(
                name=index_name,
                schema={"fields": {"embedding": {
                    "type": "dense_vector", "dimension": dimension, "metric": "euclidean"
                }}},
                deployment={"deployment_type": "managed", "cloud": cloud, "region": region},
                timeout=120,
            )
        description = client.indexes.describe(index_name)
        schema = _mapping(description.schema) if description.schema is not None else {}
        embedding = schema.get("fields", {}).get("embedding", {})
        if (embedding.get("dimension") != dimension
                or embedding.get("type") != "dense_vector"
                or embedding.get("metric") != "euclidean"):
            raise ValueError("Existing index must have a matching Euclidean embedding schema. "
                             "Choose a new --index name; the existing index was not changed.")
        self.index = client.index(index_name)

    def upsert(self, records: list[Record]) -> None:
        for record in records:
            if not record.id:
                raise ValueError("A record must have a nonempty ID.")
            validate_vector(record.values, self.dimension)
        if records:
            self.index.documents.upsert(
                namespace=self.namespace,
                documents=[{"_id": record.id, "embedding": record.values,
                            "text": record.text, "category": record.category}
                           for record in records],
            )

    def query(self, values: list[float], top_k: int = 3,
              category: str | None = None) -> list[Match]:
        validate_vector(values, self.dimension)
        validate_top_k(top_k)
        from pinecone import DenseVectorQuery

        arguments = dict(
            namespace=self.namespace,
            top_k=top_k,
            score_by=[DenseVectorQuery(field="embedding", values=values)],
            include_fields=["text", "category"],
        )
        if category is not None:
            arguments["filter"] = {"category": {"$eq": category}}
        result = self.index.documents.search(**arguments)
        return [Match(hit.id, float(hit.score), hit.text, hit.category)
                for hit in result.matches]

    def wait_until_visible(self, records: list[Record], timeout: float = 30) -> None:
        """Bound eventual-consistency waiting without suppressing service errors."""
        deadline = time.monotonic() + timeout
        expected = {record.id for record in records}
        while True:
            result = self.index.documents.fetch(namespace=self.namespace, ids=sorted(expected))
            visible = {document.id for document in result.documents.values()}
            if expected <= visible:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Upserted documents did not become visible before timeout.")
            time.sleep(min(1, max(0, deadline - time.monotonic())))

    def close(self) -> None:
        self.index.close()
        self.client.close()
