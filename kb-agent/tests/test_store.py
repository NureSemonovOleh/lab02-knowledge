import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore


def test_incremental_indexing(vault, store):
    first = index_vault(vault, store)
    assert (first.added, first.chunks, store.count()) == (4, 9, 9)

    calls = store.embedder.calls
    second = index_vault(vault, store)
    assert (second.unchanged, second.chunks) == (4, 0)
    assert store.embedder.calls == calls  # незмінні нотатки не витрачають виклики API

    note = vault / "Напої" / "Кава.md"
    text = note.read_text(encoding="utf-8")
    note.write_text(text.split("## Пропорція")[0] + "Мелють щоразу.\n", encoding="utf-8")
    third = index_vault(vault, store)
    assert (third.updated, third.unchanged, store.count()) == (1, 3, 8)  # старий фрагмент зник

    note.unlink()
    fourth = index_vault(vault, store)
    assert (fourth.deleted, store.count()) == (1, 7)
    assert "Напої/Кава.md" not in store.indexed_hashes()


def test_failed_embedding_keeps_old_chunks(vault, store, monkeypatch):
    index_vault(vault, store)
    note = vault / "Напої" / "Кава.md"
    note.write_text("# Кава\n\n## Нове\n\nтекст", encoding="utf-8")

    def fail(texts):
        raise RuntimeError("HTTP 503")

    monkeypatch.setattr(store.embedder, "embed_documents", fail)
    with pytest.raises(RuntimeError):
        index_vault(vault, store)
    assert store.count() == 9


def test_search_and_tag_filter(vault, store):
    index_vault(vault, store)
    assert store.search("грубий помел зерна для френч-пресу")[0].heading == "Кава > Помел"
    hits = store.search("чай", k=9, tag="випічка")
    assert {h.path for h in hits} == {"Випічка/Хліб.md"}
    assert store.search("чай", tag="такого тегу немає") == []


def test_empty_index(store):
    assert store.search("чай") == []


def test_embedder_mismatch():
    client = chromadb.EphemeralClient()
    KnowledgeStore(HashEmbedder(64), "mismatch", client)
    with pytest.raises(EmbedderMismatch, match="--rebuild"):
        KnowledgeStore(HashEmbedder(128), "mismatch", client)
