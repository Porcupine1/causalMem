"""Embedding engines used by persistent memory storage."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterable, List, Optional

from causalmem.llm_client import LLMUnavailable, _dotenv_value
import os


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_EMBEDDING_MODELS = [
    {
        "id": "text-embedding-3-small",
        "label": "text-embedding-3-small - cheapest, $0.02 / 1M tokens",
    },
    {
        "id": "text-embedding-3-large",
        "label": "text-embedding-3-large - most capable, $0.13 / 1M tokens",
    },
    {
        "id": "text-embedding-ada-002",
        "label": "text-embedding-ada-002 - legacy, $0.10 / 1M tokens",
    },
]


class OpenAIEmbeddingEngine:
    """Small OpenAI embeddings wrapper compatible with `build_embedding_records`."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or _dotenv_value("OPENAI_API_KEY")

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        items = [str(text) for text in texts]
        if not items:
            return []
        if not self.api_key:
            raise LLMUnavailable("OPENAI_API_KEY is not set.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMUnavailable(
                "The openai package is not installed. Install with `pip install -e .[openai]`."
            ) from exc
        client = OpenAI(api_key=self.api_key)
        response = client.embeddings.create(model=self.model, input=items)
        vectors_by_index = sorted(response.data, key=lambda item: item.index)
        return [[float(value) for value in item.embedding] for item in vectors_by_index]


class HashEmbeddingEngine:
    """Deterministic local embedding engine for tests and no-network smoke runs."""

    def __init__(self, dimensions: int = 64) -> None:
        self.model = f"hash-{dimensions}"
        self.dimensions = dimensions

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        return [_hash_vector(str(text), self.dimensions) for text in texts]


def cosine_similarity(left: List[float], right: List[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def text_hash(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _hash_vector(text: str, dimensions: int) -> List[float]:
    vector = [0.0] * dimensions
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[idx] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector
