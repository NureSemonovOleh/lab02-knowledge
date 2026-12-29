"""Векторний індекс на Chroma. Ембединги обчислюємо самі й передаємо явно."""

from dataclasses import dataclass

import chromadb

from .chunker import Chunk
from .config import KBConfig
from .embedder import Embedder


class EmbedderMismatch(RuntimeError):
    """Колекцію побудовано іншою моделлю ембедингів: індекс треба перебудувати."""


@dataclass
class Hit:
    path: str
    title: str
    heading: str
    text: str
    distance: float  # косинусна відстань: 0 означає однаковий напрям


def make_client(cfg: KBConfig):
    if cfg.chroma_host:
        return chromadb.HttpClient(host=cfg.chroma_host, port=cfg.chroma_port)
    return chromadb.PersistentClient(path=str(cfg.chroma_path))


class KnowledgeStore:
    def __init__(self, embedder: Embedder, collection: str, client):
        self.embedder = embedder
        self.client = client
        self.name = collection
        self.col = client.get_or_create_collection(
            name=collection,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedder": embedder.name},
        )
        built_with = (self.col.metadata or {}).get("embedder")
        if built_with != embedder.name:
            raise EmbedderMismatch(
                f"collection '{collection}' was built with {built_with}, current embedder is "
                f"{embedder.name}; run: python -m kb.indexer --rebuild"
            )

    def count(self) -> int:
        return self.col.count()

    def indexed_hashes(self) -> dict[str, str]:
        """{шлях нотатки: хеш вмісту} для інкрементної індексації."""
        data = self.col.get(include=["metadatas"])
        return {m["path"]: m["note_hash"] for m in data["metadatas"]}

    def replace_note(self, chunks: list[Chunk], note_hash: str, tags: list[str]) -> None:
        # Вектори рахуємо до видалення: відмова API не залишить нотатку без індексу
        vectors = self.embedder.embed_documents([c.embed_text for c in chunks])
        metadatas = []
        for c in chunks:
            meta = {
                "path": c.path,
                "title": c.title,
                "heading": c.heading,
                "ordinal": c.ordinal,
                "note_hash": note_hash,
            }
            if tags:  # порожній список Chroma не приймає
                meta["tags"] = tags
            metadatas.append(meta)
        self.delete_note(chunks[0].path)
        self.col.upsert(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=metadatas,
        )

    def delete_note(self, path: str) -> None:
        self.col.delete(where={"path": path})

    def search(self, query: str, k: int = 4, tag: str | None = None) -> list[Hit]:
        total = self.count()
        if total == 0:
            return []
        result = self.col.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(k, total),
            where={"tags": {"$contains": tag}} if tag else None,
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(m["path"], m["title"], m["heading"], text, float(distance))
            for text, m, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
            )
        ]
