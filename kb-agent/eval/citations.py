"""Чи кожне посилання [[...]] у відповіді веде на джерело, яке агент справді отримав.

    uv run python -m eval.citations traces/trace_....json [ще трасування]

Перевірка не бачить, чи твердження відповідає змісту джерела: це оцінює людина.
"""

import json
import re
import sys
from pathlib import Path

CITATION = re.compile(r"\[\[([^\]]+)\]\]")
SOURCE = re.compile(r'<(?:fragment|note) source="\[\[([^\]]+)\]\]"')


def check_citations(answer: str | None, observations: list[str]) -> dict:
    cited = CITATION.findall(answer or "")
    sources = {s for text in observations for s in SOURCE.findall(text or "")}
    titles = {s.split("#")[0] for s in sources}
    # Посилання на нотатку без розділу чи на інший її розділ приймаємо, якщо нотатку отримано
    valid = [c for c in cited if c in sources or c.split("#")[0] in titles]
    return {
        "cited": len(cited),
        "valid": len(valid),
        "invalid": sorted(set(cited) - set(valid)),
        "grounded": bool(cited) and len(valid) == len(cited),
    }


def main() -> None:
    for name in sys.argv[1:]:
        data = json.loads(Path(name).read_text(encoding="utf-8"))
        observations = [r["observation"] for r in data["trace"] if r["observation"]]
        result = check_citations(data["final_answer"], observations)
        print(f"{name}: {json.dumps(result, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
