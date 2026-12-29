"""Оцінювання пошуку: hit@k, MRR і калібрування порогу відстані.

uv run python -m eval.eval_retrieval [-k 4]
uv run python -m eval.eval_retrieval --compare   # три моделі ембедингів
"""

import argparse
import json
from pathlib import Path

import chromadb

from kb.embedder import Embedder, GeminiEmbedder, MiniLMEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore, make_client

HERE = Path(__file__).parent


def evaluate(store: KnowledgeStore, cases: list[dict], k: int) -> dict:
    """Метрики ранжування; поріг відстані на них не впливає."""
    rows = []
    for case in cases:
        hits = store.search(case["query"], k)
        ranks = [n for n, hit in enumerate(hits, 1) if hit.path in case["expected"]]
        rank = ranks[0] if ranks else None
        rows.append(
            {
                "query": case["query"],
                "expected": case["expected"],
                "top": [h.path for h in hits],
                "rank": rank,
                "best_distance": round(hits[0].distance, 3) if hits else None,
                # відстань до першого правильного фрагмента: саме її має пропустити поріг
                "expected_distance": round(hits[rank - 1].distance, 3) if rank else None,
            }
        )
    in_scope = [r for r in rows if r["expected"]]
    amount = len(in_scope) or 1
    return {
        "k": k,
        "hit_at_k": round(sum(r["rank"] is not None for r in in_scope) / amount, 3),
        "mrr": round(sum(1 / r["rank"] for r in in_scope if r["rank"]) / amount, 3),
        "rows": rows,
    }


def calibrate(rows: list[dict], thresholds: list[float]) -> list[dict]:
    """Для кожного порогу: хибні відмови (запити в базі) і хибні прийняття (поза базою)."""
    inside = [r for r in rows if r["expected"]]
    outside = [r for r in rows if not r["expected"]]
    return [
        {
            "threshold": t,
            "false_rejects": sum(
                r["expected_distance"] is None or r["expected_distance"] > t for r in inside
            ),
            "false_accepts": sum(
                r["best_distance"] is not None and r["best_distance"] <= t for r in outside
            ),
        }
        for t in thresholds
    ]


def threshold_grid(rows: list[dict], step: float = 0.02) -> list[float]:
    """Сітка порогів, що охоплює всі виміряні відстані."""
    values = [r["best_distance"] for r in rows] + [r["expected_distance"] for r in rows]
    values = [v for v in values if v is not None]
    first, last = int(min(values) / step), int(max(values) / step) + 1
    return [round(n * step, 2) for n in range(first, last + 1)]


def best_threshold(table: list[dict]) -> float:
    """Середина найкращого діапазону: запас з обох боків."""
    errors = [r["false_rejects"] + r["false_accepts"] for r in table]
    best = [r["threshold"] for r, e in zip(table, errors, strict=True) if e == min(errors)]
    return best[len(best) // 2]


def print_report(report: dict, table: list[dict]) -> None:
    print("ранг  відстань  запит")
    for r in report["rows"]:
        print(f"{r['rank'] or '-':>4}  {r['best_distance']:.3f}     {r['query']}")
    print(f"\nhit@{report['k']} = {report['hit_at_k']}, MRR = {report['mrr']}\n")
    print("поріг  хибні відмови  хибні прийняття")
    for r in table:
        print(f"{r['threshold']:.2f}   {r['false_rejects']:>13}  {r['false_accepts']:>15}")


def compare(vault: Path, chunk_chars: int, cases: list[dict], k: int, file: Path) -> None:
    """Окрема тимчасова колекція для кожної моделі; робочий індекс не змінюється.

    Моделі, які вже є у файлі результатів, пропускає: обірваний запуск можна продовжити.
    """
    client = chromadb.EphemeralClient()
    embedders: list[Embedder] = [
        MiniLMEmbedder(),
        GeminiEmbedder("gemini-embedding-001"),
        GeminiEmbedder("gemini-embedding-2"),
    ]
    results = json.loads(file.read_text(encoding="utf-8")) if file.exists() else []
    done = {r["embedder"] for r in results}
    for number, embedder in enumerate(embedders):
        if embedder.name in done:
            continue
        store = KnowledgeStore(embedder, f"compare_{number}", client)
        index_vault(vault, store, chunk_chars)
        report = evaluate(store, cases, k)
        # Масштаб відстаней у моделей різний, тому поріг калібруємо для кожної окремо
        table = calibrate(report["rows"], threshold_grid(report["rows"]))
        threshold = best_threshold(table)
        chosen = next(r for r in table if r["threshold"] == threshold)
        results.append(
            {
                "embedder": embedder.name,
                "hit_at_k": report["hit_at_k"],
                "mrr": report["mrr"],
                **chosen,
                "rows": report["rows"],
            }
        )
        print(
            f"{embedder.name}: hit@{k} = {report['hit_at_k']}, MRR = {report['mrr']}, "
            f"поріг {threshold}: хибних відмов {chosen['false_rejects']}, "
            f"хибних прийнять {chosen['false_accepts']}",
            flush=True,
        )
        save(file, results)


def save(file: Path, result: dict | list) -> None:
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    file.write_text(text, encoding="utf-8")


def main() -> None:
    from kb.config import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--set", type=Path, default=HERE / "retrieval_set.json")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--compare", action="store_true", help="порівняти моделі ембедингів")
    args = parser.parse_args()

    cfg = load_config()
    cases = json.loads(args.set.read_text(encoding="utf-8"))
    missing = [p for c in cases for p in c["expected"] if not (cfg.vault_path / p).is_file()]
    if missing:
        raise SystemExit(f"У сховищі немає очікуваних нотаток: {missing}")

    args.out.mkdir(parents=True, exist_ok=True)
    if args.compare:
        compare(cfg.vault_path, cfg.chunk_chars, cases, args.k, args.out / "models.json")
        return
    embedder = GeminiEmbedder(cfg.embed_model, cfg.embed_dim)
    store = KnowledgeStore(embedder, cfg.collection, make_client(cfg))
    report = evaluate(store, cases, args.k)
    table = calibrate(report["rows"], threshold_grid(report["rows"]))
    print_report(report, table)
    print(f"\nрекомендований поріг: {best_threshold(table)}, зараз {cfg.max_distance}")
    save(args.out / "retrieval.json", {"embedder": embedder.name, **report, "calibration": table})


if __name__ == "__main__":
    main()
