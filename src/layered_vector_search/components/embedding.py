"""Embedding backends: deterministic local hash and local Ollama embeddings."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

import requests


class HashEmbeddingModel:
    """Fast deterministic embedding for tests/offline setups."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_single(text) for text in texts]

    def _embed_single(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vector

        for token in tokens:
            vector_index = self._index_for_token(token)
            sign = self._sign_for_token(token)
            vector[vector_index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def _index_for_token(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], byteorder="little", signed=False) % self.dimensions

    @staticmethod
    def _sign_for_token(token: str) -> float:
        digest = hashlib.md5(token.encode("utf-8")).digest()  # noqa: S324 - deterministic sign only
        return 1.0 if digest[0] % 2 == 0 else -1.0


class OllamaEmbeddingModel:
    """Uses a local Ollama embedding model via HTTP."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout_seconds: int = 60,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            embedding = payload.get("embedding")
            if not isinstance(embedding, list):
                raise ValueError("Invalid embedding response from Ollama")
            vectors.append([float(value) for value in embedding])
        return vectors
