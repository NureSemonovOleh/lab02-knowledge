"""Експеримент: кожен запит eval/queries.json у режимах oneshot, rag і agent.

    uv run python -m eval.run_experiment --repeats 3 --budget 55

Запуск відновлюваний: наявні файли eval/runs/ не перезаписуються. Прогін, зірваний
відмовою API, записується в api_failures.log і повторюється, щоб паузи між повторами
не спотворювали час. Зупинка агента за лімітом кроків - це результат, його зараховують.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ["oneshot", "rag", "agent"]


def failure_reason(data: dict) -> str | None:
    if data["stop_reason"] in {"max_llm_calls", "model_error"}:
        return data["stop_reason"]
    if data["mode"] == "agent" and data["llm_calls"] != data["steps"]:
        return "API retries inside the run"
    return None if data["final_answer"] else "empty answer"


def run_once(mode: str, query: str, target: Path) -> str | None:
    """Повертає None, якщо прогін зараховано, інакше причину відмови."""
    pending = target.with_suffix(".pending")
    process = subprocess.run(
        [sys.executable, "main.py", query, "--mode", mode, "--trace", str(pending)],
        check=False,
        cwd=HERE.parent,
        capture_output=True,
        text=True,
    )
    if not pending.exists():
        return (process.stderr.strip().splitlines() or ["no output"])[-1][:200]
    reason = failure_reason(json.loads(pending.read_text(encoding="utf-8")))
    if reason:
        pending.unlink()
        return reason
    pending.rename(target)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, default=HERE / "queries.json")
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pause", type=float, default=2.0, help="пауза між прогонами, с")
    parser.add_argument("--budget", type=float, default=55.0, help="не починати прогін після, с")
    args = parser.parse_args()

    runs = args.runs.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    queries = json.loads(args.queries.read_text(encoding="utf-8"))
    started, left = time.monotonic(), 0
    for repeat in range(1, args.repeats + 1):
        for query in queries:
            for mode in MODES:
                target = runs / f"{query['id']}_{mode}_{repeat}.json"
                if target.exists():
                    continue
                if time.monotonic() - started > args.budget:
                    left += 1
                    continue
                failure = run_once(mode, query["text"], target)
                if failure:
                    left += 1
                    with (runs / "api_failures.log").open("a", encoding="utf-8") as log:
                        log.write(f"{time.strftime('%F %T')} {target.stem}: {failure}\n")
                print(f"{target.stem}: {failure or 'ok'}", flush=True)
                time.sleep(args.pause)
    print(f"залишилося прогонів: {left}")


if __name__ == "__main__":
    main()
