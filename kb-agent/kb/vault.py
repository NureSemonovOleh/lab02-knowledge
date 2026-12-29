"""Читання сховища Obsidian: властивості YAML, теги, вікі-посилання."""

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import frontmatter

# [[Нотатка]], [[Нотатка|підпис]], [[Нотатка#Розділ|підпис]]
WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#([^\]|]*))?(?:\|([^\]]+))?\]\]")
# #тег у тексті; заголовок "# Назва" не збігається, бо після # стоїть пробіл
INLINE_TAG = re.compile(r"(?<![\w&#/])#([^\W\d][\w/-]*)")
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)


@dataclass
class Note:
    path: str  # шлях відносно сховища, з прямими скісними
    title: str
    body: str  # текст без властивостей
    tags: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    properties: dict[str, str] = field(default_factory=dict)
    content_hash: str = ""


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.split(",")
    return [str(v).strip() for v in value if str(v).strip()]


def strip_wikilinks(text: str) -> str:
    """[[A|b]] -> b, [[A#Розділ]] -> A, [[A]] -> A."""
    return WIKILINK.sub(lambda m: (m.group(3) or m.group(1)).strip(), text)


def is_service(relative: Path) -> bool:
    """Службове: .obsidian, .trash, _templates та інші імена з «.» або «_»."""
    return any(part.startswith((".", "_")) for part in relative.parts)


def parse_note(vault: Path, file: Path) -> Note:
    raw = file.read_text(encoding="utf-8")
    post = frontmatter.loads(raw)
    prose = CODE.sub("", post.content)
    tags = [t.lstrip("#") for t in _as_list(post.get("tags"))]
    tags += [t for t in INLINE_TAG.findall(prose)]
    return Note(
        path=file.relative_to(vault).as_posix(),
        title=file.stem,  # посилання [[...]] в Obsidian ведуть на ім'я файла
        body=post.content,
        tags=list(dict.fromkeys(tags)),
        aliases=_as_list(post.get("aliases")),
        links=sorted({m.group(1).strip() for m in WIKILINK.finditer(prose)}),
        properties={k: "" if v is None else str(v) for k, v in post.metadata.items()},
        content_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    )


def note_files(vault: Path) -> Iterator[Path]:
    for file in sorted(vault.rglob("*.md")):
        if not is_service(file.relative_to(vault)):
            yield file


def iter_notes(vault: Path) -> Iterator[Note]:
    for file in note_files(vault):
        yield parse_note(vault, file)


def resolve_note_path(vault: Path, name: str) -> Path:
    """Безпечно перетворює шлях або назву нотатки на файл усередині сховища.

    Піднімає ValueError для шляху поза сховищем або до службової теки і
    FileNotFoundError, якщо нотатки немає.
    """
    vault = vault.resolve()
    candidate = name.strip().removeprefix("[[").removesuffix("]]")
    candidate = candidate.split("|")[0].split("#")[0].strip()
    if not candidate or "\0" in candidate:
        raise ValueError(f"invalid note path: {name!r}")
    if not candidate.endswith(".md"):
        candidate += ".md"
    target = (vault / candidate).resolve()  # розкриває .. і символічні посилання
    if not target.is_relative_to(vault):
        raise ValueError(f"path outside the vault: {name!r}")
    if is_service(target.relative_to(vault)):
        raise ValueError(f"service files are not notes: {name!r}")
    if target.is_file():
        return target
    stem = Path(candidate).stem.casefold()
    for file in note_files(vault):
        if file.stem.casefold() == stem and file.resolve().is_relative_to(vault):
            return file
    raise FileNotFoundError(name)
