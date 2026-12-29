"""Моделі ембедингів: Gemini для роботи, MiniLM для порівняння, Hash для тестів."""

import hashlib
import math
import re
import time
from typing import Protocol

from google import genai
from google.genai import errors, types

RETRIES = 4
RETRY_DELAY_S = 15.0  # 15 + 30 + 45 с: квота Free Tier (100 текстів за хвилину) встигає оновитися


class Embedder(Protocol):
    name: str  # потрапляє в метадані колекції
    calls: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class GeminiEmbedder:
    """gemini-embedding-001: task_type; gemini-embedding-2: префікс задачі в тексті."""

    def __init__(self, model: str = "gemini-embedding-001", dim: int = 768, batch_size: int = 50):
        self.model, self.dim = model, dim
        self.has_task_type = model == "gemini-embedding-001"
        self.batch_size = batch_size if self.has_task_type else 1
        self.name = f"{model}:{dim}"
        self.calls = 0
        self._client = genai.Client(http_options=types.HttpOptions(timeout=45_000))

    def _request(self, texts: list[str], task: str) -> list[list[float]]:
        config = types.EmbedContentConfig(
            output_dimensionality=self.dim, task_type=task if self.has_task_type else None
        )
        for attempt in range(1, RETRIES + 1):
            self.calls += 1
            try:
                response = self._client.models.embed_content(
                    model=self.model, contents=texts, config=config
                )
                break
            except errors.APIError as exc:
                if attempt == RETRIES or not (exc.code == 429 or exc.code >= 500):
                    raise
                time.sleep(RETRY_DELAY_S * attempt)
        vectors = [_normalize(list(e.values)) for e in response.embeddings]
        if len(vectors) != len(texts):
            raise RuntimeError(f"{self.model}: {len(texts)} texts -> {len(vectors)} vectors")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self.has_task_type:
            texts = [f"title: none | text: {t}" for t in texts]
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors += self._request(texts[i : i + self.batch_size], "RETRIEVAL_DOCUMENT")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not self.has_task_type:
            text = f"task: search result | query: {text}"
        return self._request([text], "RETRIEVAL_QUERY")[0]


class MiniLMEmbedder:
    """Стандартна модель Chroma all-MiniLM-L6-v2 (локально, лише для порівняння)."""

    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self.name = "all-MiniLM-L6-v2:384"
        self.calls = 0
        self._function = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [_normalize([float(x) for x in vector]) for vector in self._function(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashEmbedder:
    """Детерміновані вектори з триграм символів, лише для тестів.

    Відображають лексичну, а не смислову схожість.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-trigram:{dim}"
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                digest = hashlib.md5(padded[i : i + 3].encode()).digest()
                vector[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        return _normalize(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
