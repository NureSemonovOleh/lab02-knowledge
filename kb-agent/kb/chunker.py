"""Розбиття нотатки на фрагменти за заголовками Markdown."""

import re
from dataclasses import dataclass

from .vault import Note, strip_wikilinks

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass
class Chunk:
    id: str  # "<шлях>::<номер>", стабільний між переіндексаціями
    path: str
    title: str
    heading: str  # "Нотатка > Розділ"
    ordinal: int
    text: str  # текст фрагмента, як у нотатці
    embed_text: str  # контекст + текст без [[ ]]


def split_sections(body: str) -> list[tuple[str, str]]:
    """Пари (шлях заголовків, текст). Рядки всередині ``` заголовками не вважаються."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    lines: list[str] = []
    in_code = False

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            sections.append((" > ".join(title for _, title in stack), text))
        lines.clear()

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, strip_wikilinks(match.group(2))))
        else:
            lines.append(line)
    flush()
    return sections


def pack(paragraphs: list[str], max_chars: int) -> list[str]:
    """Об'єднує абзаци в шматки до max_chars; довший абзац ріже по пробілу."""
    parts: list[str] = []
    current = ""
    for paragraph in paragraphs:
        while len(paragraph) > max_chars:
            cut = paragraph.rfind(" ", 1, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                parts.append(current)
                current = ""
            parts.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if current and len(current) + len(paragraph) + 2 > max_chars:
            parts.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        parts.append(current)
    return parts


def chunk_note(note: Note, max_chars: int = 1200) -> list[Chunk]:
    chunks: list[Chunk] = []
    names = ", ".join([note.title, *note.aliases])
    for heading, text in split_sections(note.body):
        heading = heading or note.title
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        for part in pack(paragraphs, max_chars):
            context = f"Нотатка: {names}\nРозділ: {heading}\n"
            if note.tags:
                context += f"Теги: {', '.join(note.tags)}\n"
            number = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{note.path}::{number}",
                    path=note.path,
                    title=note.title,
                    heading=heading,
                    ordinal=number,
                    text=part,
                    embed_text=f"{context}\n{strip_wikilinks(part)}",
                )
            )
    return chunks
