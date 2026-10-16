"""Run a text-to-vector-to-retrieval demonstration."""

import argparse
import json
import os

from embeddings import LexicalEncoder, SentenceTransformerEncoder
from stores import LocalVectorStore, PineconeVectorStore, Record


DOCUMENTS = [
    ("bicycle", "Cycling intervals improve bicycle endurance and leg strength.", "sport"),
    ("swimming", "Swimming drills improve breathing and water technique.", "sport"),
    ("running", "Running intervals improve endurance for a long race.", "sport"),
    ("vectors", "Vector databases retrieve similar embeddings for semantic search.", "technology"),
    ("python", "Python applications use functions and modules to organize code.", "technology"),
    ("cooking", "Slow cooking turns fresh vegetables into a warm soup.", "food"),
]


def run(args):
    texts = [text for _, text, _ in DOCUMENTS]
    if args.backend == "pinecone":
        if not os.environ.get("PINECONE_API_KEY"):
            raise ValueError("Set PINECONE_API_KEY before using the Pinecone backend.")
        encoder = SentenceTransformerEncoder(args.model)
        store = PineconeVectorStore(encoder.dimension, args.index, args.namespace,
                                    args.cloud, args.region)
        score_kind = "service score; compare only within this backend"
    else:
        encoder = LexicalEncoder(texts)
        store = LocalVectorStore(encoder.dimension)
        score_kind = "negative squared Euclidean distance; higher is closer"
    try:
        vectors = encoder.encode(texts)
        records = [Record(record_id, vector, text, category)
                   for (record_id, text, category), vector in zip(DOCUMENTS, vectors)]
        store.upsert(records)
        if args.backend == "pinecone":
            store.wait_until_visible(records)
        matches = store.query(encoder.encode([args.query])[0], args.top_k, args.category)
        return {"backend": args.backend, "dimension": encoder.dimension,
                "encoder": "sentence-transformer" if args.backend == "pinecone" else "lexical",
                "query": args.query, "score_kind": score_kind,
                "matches": [match.__dict__ for match in matches]}
    finally:
        store.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--backend", choices=["local", "pinecone"], default="local")
    result.add_argument("--query", default="cycling endurance intervals")
    result.add_argument("--top-k", type=int, default=3)
    result.add_argument("--category", choices=["sport", "technology", "food"])
    result.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    result.add_argument("--index", default="sentence-vector-search")
    result.add_argument("--namespace", default="vector-search-demo")
    result.add_argument("--cloud", default="aws")
    result.add_argument("--region", default="us-east-1")
    return result


if __name__ == "__main__":
    arguments = parser()
    try:
        print(json.dumps(run(arguments.parse_args()), indent=2))
    except (ValueError, ImportError, TimeoutError) as error:
        arguments.exit(2, f"Error: {error}\n")
