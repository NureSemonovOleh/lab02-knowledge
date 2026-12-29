"""Перегляд колекції без ембедингів і API: python -m kb.browse [назва нотатки]

Замінює `chroma browse --local`: у Chroma 1.5.9 ця команда звертається до ендпойнта
/search, а локальний сервер відповідає 501 Not Implemented.
"""

import sys

from .config import load_config
from .store import make_client


def main() -> None:
    cfg = load_config()
    collection = make_client(cfg).get_collection(cfg.collection, embedding_function=None)
    title = " ".join(sys.argv[1:])
    data = collection.get(
        where={"title": title} if title else None,
        include=["documents", "metadatas", "embeddings"],
    )
    print(f"collection '{collection.name}': {collection.count()} chunks, {collection.metadata}")
    for number, identifier in enumerate(data["ids"]):
        meta, text = data["metadatas"][number], data["documents"][number]
        print(f"{identifier} | {meta['heading']} | {', '.join(meta.get('tags', []))}")
        print(f"    dim {len(data['embeddings'][number])} | {' '.join(text.split())[:80]}")


if __name__ == "__main__":
    main()
