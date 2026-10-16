"""Interchangeable lexical and neural text encoders."""

from collections import Counter
import math
import re


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class LexicalEncoder:
    """Normalized term counts in a corpus-fitted vocabulary; no neural inference."""

    def __init__(self, documents: list[str]):
        self.vocabulary = sorted({word for text in documents for word in tokens(text)})
        if not self.vocabulary:
            raise ValueError("The corpus must contain at least one word.")
        self.dimension = len(self.vocabulary)

    def encode(self, texts: list[str]) -> list[list[float]]:
        result = []
        for text in texts:
            counts = Counter(tokens(text))
            vector = [float(counts[word]) for word in self.vocabulary]
            norm = math.sqrt(sum(value * value for value in vector))
            if norm == 0:
                raise ValueError("Text has no words in the fitted vocabulary.")
            result.append([value / norm for value in vector])
        return result


class SentenceTransformerEncoder:
    """Generate normalized neural embeddings with an optional local model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        if not isinstance(self.dimension, int) or self.dimension < 1:
            raise ValueError("The model did not report a valid embedding dimension.")

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()
