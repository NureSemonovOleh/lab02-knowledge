"""Спільні фікстури: тестове сховище, індекс у пам'яті, вектори без API."""

import shutil
import uuid
from pathlib import Path

import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore
from kb.tools import KnowledgeTools


@pytest.fixture
def vault(tmp_path) -> Path:
    """Копія, яку тест може змінювати."""
    return Path(shutil.copytree(Path(__file__).parent / "vault", tmp_path / "vault"))


@pytest.fixture
def store() -> KnowledgeStore:
    # EphemeralClient ділить пам'ять у межах процесу, тому назва колекції унікальна
    return KnowledgeStore(HashEmbedder(), f"test_{uuid.uuid4().hex}", chromadb.EphemeralClient())


@pytest.fixture
def tools(vault, store) -> KnowledgeTools:
    index_vault(vault, store)
    # У лексичних векторів HashEmbedder свій масштаб відстаней
    return KnowledgeTools(store, vault, max_distance=0.8, confirm=lambda title, text: True)
