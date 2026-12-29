"""Перевірка сховища за вимогами ЛР 2 до індексації: python -m kb.check_vault"""

import re
from collections import Counter
from pathlib import Path

from .chunker import chunk_note
from .vault import iter_notes

MIN_NOTES = 15
SECRET = re.compile(r"AIza[\w-]{20,}|-----BEGIN|(?:password|пароль)\s*[:=]\s*\S+", re.IGNORECASE)


def check_vault(vault: Path) -> list[str]:
    """Повертає перелік порушень; порожній список означає, що сховище готове."""
    notes = list(iter_notes(vault))
    problems: list[str] = []
    folders = {n.path.split("/")[0] for n in notes if "/" in n.path}
    if len(notes) < MIN_NOTES:
        problems.append(f"нотаток {len(notes)}, потрібно щонайменше {MIN_NOTES}")
    if not 3 <= len(folders) <= 5:
        problems.append(f"папок {len(folders)}, потрібно 3-5")
    names = {n.title.casefold() for n in notes}
    for title, amount in Counter(n.title.casefold() for n in notes).items():
        if amount > 1:
            problems.append(f"назва «{title}» повторюється {amount} рази")

    connected: set[str] = set()
    for note in notes:
        for key in ("tags", "source", "updated"):
            filled = note.tags if key == "tags" else note.properties.get(key, "").strip()
            if not filled:
                problems.append(f"{note.path}: порожня властивість {key}")
        sections = re.findall(r"^## .+$", note.body, re.MULTILINE)
        if len(sections) < 2:
            problems.append(f"{note.path}: розділів ## {len(sections)}, потрібно щонайменше 2")
        targets = {Path(link).name.casefold() for link in note.links} - {note.title.casefold()}
        for link in sorted(targets - names):
            problems.append(f"{note.path}: посилання на неіснуючу нотатку «{link}»")
        if targets & names:
            connected |= {note.title.casefold()} | (targets & names)
        else:
            problems.append(f"{note.path}: немає жодного дійсного вікі-посилання")
        if SECRET.search(note.body):
            problems.append(f"{note.path}: схоже на ключ або пароль")
    problems += [f"ізольована нотатка «{name}»" for name in sorted(names - connected)]
    return problems


def main() -> None:
    from .config import load_config

    cfg = load_config()
    notes = list(iter_notes(cfg.vault_path))
    folders = Counter(n.path.rpartition("/")[0] or "(корінь)" for n in notes)
    for folder, amount in sorted(folders.items()):
        print(f"{folder}: {amount}")
    lengths = [len(c.text) for n in notes for c in chunk_note(n, cfg.chunk_chars)]
    if lengths:
        print(
            f"нотаток {len(notes)}, фрагментів {len(lengths)}; символів у фрагменті: "
            f"мін. {min(lengths)}, середнє {sum(lengths) // len(lengths)}, макс. {max(lengths)}"
        )
    problems = check_vault(cfg.vault_path)
    print("\n".join(f"- {p}" for p in problems) or "Сховище відповідає вимогам.")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
