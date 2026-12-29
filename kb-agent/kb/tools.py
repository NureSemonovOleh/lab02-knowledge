"""Дії агента над базою знань. Повертають рядки-спостереження."""

from collections.abc import Callable
from datetime import date
from html import escape
from pathlib import Path

from .store import KnowledgeStore
from .vault import parse_note, resolve_note_path, strip_wikilinks

NOT_FOUND = "NOT_FOUND"
INBOX = "Inbox"
FORBIDDEN_IN_TITLE = set('#^[]|:\\/?*"<>')


def neutralize(text: str) -> str:
    """Текст нотатки не може закрити тег-обгортку й видати себе за інструкцію."""
    for tag in ("fragment", "note"):
        text = text.replace(f"</{tag}", f"&lt;/{tag}").replace(f"<{tag}", f"&lt;{tag}")
    return text


def ask_in_terminal(title: str, text: str) -> bool:
    print(f"\nАгент хоче створити нотатку {INBOX}/{title}.md:\n---\n{text}\n---")
    try:
        return input("Дозволити? [y/N] ").strip().lower() in {"y", "yes", "т", "так"}
    except EOFError:
        return False


class KnowledgeTools:
    def __init__(
        self,
        store: KnowledgeStore,
        vault: Path,
        top_k: int = 4,
        max_distance: float = 0.32,
        max_note_chars: int = 4000,
        confirm: Callable[[str, str], bool] = ask_in_terminal,
    ):
        self.store, self.vault = store, vault
        self.top_k, self.max_distance = top_k, max_distance
        self.max_note_chars = max_note_chars
        self.confirm = confirm

    def search_knowledge(self, query: str, tag: str | None = None) -> str:
        """Семантичний пошук фрагментів нотаток, найближчих до запиту."""
        hits = self.store.search(query, self.top_k, tag)
        relevant = [h for h in hits if h.distance <= self.max_distance]
        if not relevant:
            best = f"{hits[0].distance:.3f}" if hits else "n/a"
            return (
                f"{NOT_FOUND}: no notes closer than {self.max_distance} "
                f"for query '{query}' (best distance: {best})."
            )
        return "\n".join(
            f'<fragment source="[[{h.title}#{h.heading.split(" > ")[-1]}]]" '
            f'path="{escape(h.path)}" distance="{h.distance:.3f}">\n'
            f"{neutralize(strip_wikilinks(h.text))}\n</fragment>"
            for h in relevant
        )

    def read_note(self, path: str) -> str:
        """Повний текст нотатки (деталі поза знайденим фрагментом)."""
        try:
            file = resolve_note_path(self.vault, path)
        except ValueError as exc:
            return f"ERROR: {exc}"
        except FileNotFoundError:
            return f"{NOT_FOUND}: note '{path}' does not exist."
        note = parse_note(self.vault.resolve(), file)
        text = neutralize(strip_wikilinks(note.body).strip())
        if len(text) > self.max_note_chars:
            text = text[: self.max_note_chars] + "\n[...truncated]"
        return (
            f'<note source="[[{note.title}]]" path="{escape(note.path)}" '
            f'tags="{", ".join(note.tags)}" links="{", ".join(note.links) or "none"}">\n'
            f"{text}\n</note>"
        )

    def write_note(self, title: str, text: str) -> str:
        """Створює нову нотатку в Inbox/ лише після підтвердження людиною."""
        title = title.strip()
        if not title or title.startswith((".", "_")) or FORBIDDEN_IN_TITLE & set(title):
            return f"ERROR: invalid note title: {title!r}"
        inbox = (self.vault / INBOX).resolve()
        file = inbox / f"{title}.md"
        if not inbox.is_relative_to(self.vault.resolve()):
            return "ERROR: Inbox is outside the vault"
        if file.exists():
            return f"ERROR: note '{INBOX}/{title}.md' already exists; overwriting is not allowed"
        if not self.confirm(title, text):
            return "DENIED: the user did not approve the note. Do not try again."
        inbox.mkdir(exist_ok=True)
        header = f"---\ntags: [inbox]\nsource: AI-агент\nupdated: {date.today()}\n---\n"
        with file.open("x", encoding="utf-8") as output:
            output.write(f"{header}# {title}\n\n{text.strip()}\n")
        return f"CREATED: {INBOX}/{title}.md"


def build_tools() -> KnowledgeTools:
    """Збирає робочі інструменти з параметрів .env."""
    from .config import load_config
    from .embedder import GeminiEmbedder
    from .store import make_client

    cfg = load_config()
    embedder = GeminiEmbedder(cfg.embed_model, cfg.embed_dim)
    store = KnowledgeStore(embedder, cfg.collection, make_client(cfg))
    return KnowledgeTools(store, cfg.vault_path, cfg.top_k, cfg.max_distance)
