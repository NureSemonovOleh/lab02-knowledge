import argparse
import json
import time
from pathlib import Path

from agent.loop import MAX_LLM_CALLS, MAX_STEPS, run_agent
from agent.reasoning import MODEL, USAGE
from baseline import one_shot_answer, rag_answer
from eval.citations import check_citations
from kb.tools import build_tools

TRACES = Path(__file__).parent / "traces"


def save_trace(payload: dict, path: Path | None) -> Path:
    path = path or TRACES / f"trace_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент з базою знань Obsidian + Chroma (ЛР 2)")
    parser.add_argument("goal", help="питання до бази знань у лапках")
    parser.add_argument("--mode", choices=["agent", "rag", "oneshot"], default="agent")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--max-llm-calls", type=int, default=MAX_LLM_CALLS)
    parser.add_argument("--allow-write", action="store_true", help="дозволити дію write_note")
    parser.add_argument("--trace", type=Path, help="куди зберегти результат (JSON)")
    args = parser.parse_args()

    tools = None if args.mode == "oneshot" else build_tools()
    steps, llm_calls, stop_reason, trace = 1, 1, "finish", []
    started = time.perf_counter()
    if args.mode == "oneshot":
        answer = one_shot_answer(args.goal)
    elif args.mode == "rag":
        answer, fragments = rag_answer(args.goal, tools)
        trace = [{"step": 1, "action": "fixed_search", "observation": fragments}]
    else:
        state = run_agent(
            args.goal,
            tools,
            max_steps=args.max_steps,
            max_llm_calls=args.max_llm_calls,
            allow_write=args.allow_write,
        )
        answer, trace = state.final_answer, state.trace
        steps, llm_calls, stop_reason = state.step, state.llm_calls, state.stop_reason
    seconds = round(time.perf_counter() - started, 2)

    embedding_calls = tools.store.embedder.calls if tools else 0
    citations = check_citations(answer, [r["observation"] for r in trace if r["observation"]])
    print(f"\nFINAL ANSWER:\n{answer}")
    print(
        f"\n[{args.mode}] steps: {steps}, LLM calls: {llm_calls}, embedding calls: "
        f"{embedding_calls}, stop: {stop_reason}, time: {seconds:.2f} s"
    )
    print(f"citations: {json.dumps(citations, ensure_ascii=False)}")
    payload = {
        "mode": args.mode,
        "model": MODEL,
        "goal": args.goal,
        "stop_reason": stop_reason,
        "steps": steps,
        "llm_calls": llm_calls,
        "embedding_calls": embedding_calls,
        "seconds": seconds,
        **USAGE,
        "citations": citations,
        "final_answer": answer,
        "trace": trace,
    }
    if args.mode == "agent" or args.trace:
        print(f"trace saved: {save_trace(payload, args.trace)}")


if __name__ == "__main__":
    main()
