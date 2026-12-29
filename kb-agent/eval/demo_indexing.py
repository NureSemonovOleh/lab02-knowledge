"""Чотири запуски індексатора: первинний, без змін, після редагування, після видалення.

    uv run python -m eval.demo_indexing

Працює на тимчасовій копії сховища, тому нотатки й робочий індекс не змінюються.
"""

import shutil
import tempfile
import time
from pathlib import Path

import chromadb

from kb.config import load_config
from kb.embedder import GeminiEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore
from kb.vault import note_files


def main() -> None:
    cfg = load_config()
    embedder = GeminiEmbedder(cfg.embed_model, cfg.embed_dim)
    store = KnowledgeStore(embedder, "demo_indexing", chromadb.EphemeralClient())
    with tempfile.TemporaryDirectory() as folder:
        vault = Path(shutil.copytree(cfg.vault_path, Path(folder) / "vault"))
        edited, removed = list(note_files(vault))[:2]

        def run(title: str) -> None:
            calls, started = embedder.calls, time.perf_counter()
            report = index_vault(vault, store, cfg.chunk_chars)
            print(f"{title}\n  index: {report}")
            print(
                f"  collection: {store.count()} chunks, embedding calls: "
                f"{embedder.calls - calls}, time: {time.perf_counter() - started:.1f} s"
            )

        run("1. Первинний запуск")
        run("2. Повторний запуск без змін")
        with edited.open("a", encoding="utf-8") as file:
            file.write("\n\n## Перевірка індексації\n\nТимчасовий розділ.\n")
        run(f"3. Після редагування «{edited.stem}» (додано розділ)")
        removed.unlink()
        run(f"4. Після видалення «{removed.stem}»")


if __name__ == "__main__":
    main()
