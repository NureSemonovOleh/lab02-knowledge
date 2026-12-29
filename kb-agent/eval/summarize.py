"""Зводить eval/runs/*.json і ручні оцінки eval/scores.json у eval/results/experiment.md.

    uv run python -m eval.summarize

scores.json заповнює людина за нотатками: {"A_rag_1": {"correctness": 2, "hallucination": 0}}
"""

import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MAIN = "ABCDE"  # F: додатковий запит, у середні не входить
TITLES = {"oneshot": "One-shot", "rag": "Наївний RAG", "agent": "Агент"}


def num(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def table_row(name: str, rows: list[dict]) -> str:
    cited = sum(r["citations"]["cited"] for r in rows)
    valid = sum(r["citations"]["valid"] for r in rows)
    share = num(valid / cited, 2) if cited else "0"
    return (
        f"| {name} | {num(mean(r['correctness'] for r in rows), 2)} | {share} | "
        f"{sum(r['hallucination'] for r in rows)}/{len(rows)} | "
        f"{num(mean(r['llm_calls'] for r in rows))} | "
        f"{num(mean(r['embedding_calls'] for r in rows))} | "
        f"{num(mean(r['seconds'] for r in rows))} | "
        f"{mean(r['input_tokens'] + r['output_tokens'] for r in rows):.0f} |"
    )


def main() -> None:
    queries = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
    scores = json.loads((HERE / "scores.json").read_text(encoding="utf-8"))
    files = sorted((HERE / "runs").glob("*.json"))
    missing = [f.stem for f in files if f.stem not in scores]
    if missing:
        raise SystemExit(f"Немає ручних оцінок: {', '.join(missing)}")
    rows = []
    for file in files:
        data = json.loads(file.read_text(encoding="utf-8"))
        rows.append({"q": file.stem.split("_")[0], **data, **scores[file.stem]})

    columns = "Правильність (0-2) | Дійсні посилання | Факти поза нотатками | LLM | Ембединги | Час, с | Токени |"
    lines = ["# Результати експерименту", "", f"| Запит | Система | {columns}", "|---" * 9 + "|"]
    for query in queries:
        for mode, title in TITLES.items():
            group = [r for r in rows if r["q"] == query["id"] and r["mode"] == mode]
            lines.append(table_row(f"{query['id']} | {title}", group))
    lines += ["", "## Середні за запитами A-E", "", f"| Система | {columns}", "|---" * 8 + "|"]
    for mode, title in TITLES.items():
        lines.append(table_row(title, [r for r in rows if r["mode"] == mode and r["q"] in MAIN]))
    (HERE / "results").mkdir(exist_ok=True)
    text = "\n".join(lines) + "\n"
    (HERE / "results" / "experiment.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
