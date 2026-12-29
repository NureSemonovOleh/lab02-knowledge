"""Цикл агента з ЛР 1, у якому середовищем стала база знань."""

import time
from collections.abc import Callable
from functools import partial

from kb.tools import KnowledgeTools

from .errors import DecisionError, FatalModelError, TransientModelError
from .grounding import check_grounding
from .reasoning import get_decision
from .state import AgentState
from .validator import validate_decision

# Порівняння трьох тем: 3 пошуки, до 3 читань нотаток, finish і запас на одне виправлення
MAX_STEPS = 8
MAX_OBSERVATION_CHARS = 6000  # одне спостереження не займає весь контекст моделі
# Звернень до моделі може бути більше, ніж кроків: повтори після 429/5xx
MAX_LLM_CALLS = 12
RETRY_DELAY_S = 5.0

# Функцію рішень передають параметром: у тестах її замінює сценарій без LLM
DecideFn = Callable[[str, list[str], int, int], dict]


def execute_action(decision: dict, state: AgentState, tools: KnowledgeTools) -> str | None:
    """Dispatcher: перевірене рішення -> виклик методу бази знань."""
    action, args = decision["action"], decision["arguments"]
    if action == "search_knowledge":
        return tools.search_knowledge(args["query"], args.get("tag"))
    if action == "read_note":
        return tools.read_note(args["path"])
    if action == "write_note":
        return tools.write_note(args["title"], args["text"])
    if action == "finish":
        state.final_answer = args["answer"]
        state.finished = True
        state.stop_reason = "finish"
        return None
    raise DecisionError(f"no handler for action {action!r}")


def stop(state: AgentState, reason: str, message: str) -> None:
    """Аварійне завершення: програма, а не модель, вирішує зупинитися."""
    state.finished = True
    state.stop_reason = reason
    state.final_answer = f"Агент зупинився: {message}, фінальної відповіді немає."


def request_decision(
    state: AgentState, decide: DecideFn, max_steps: int, max_llm_calls: int, retry_delay: float
) -> dict | None:
    """OBSERVE + REASON з повтором тимчасових відмов API; None, якщо бюджет вичерпано."""
    while state.llm_calls < max_llm_calls:
        state.llm_calls += 1
        try:
            return decide(state.goal, state.observations, state.step, max_steps)
        except TransientModelError as exc:
            print(f"  [повтор: {exc}; викликів LLM: {state.llm_calls}/{max_llm_calls}]")
            if state.llm_calls < max_llm_calls:
                time.sleep(retry_delay)
    return None


def print_step(record: dict) -> None:
    print(f"\nSTEP {record['step']}")
    print(f"  ACTION:      {record['action']} {record['arguments'] or ''}")
    if record["decision_summary"]:
        print(f"  DECISION:    {record['decision_summary']}")
    if record["observation"] is not None:
        first = record["observation"].splitlines()[0][:110]
        print(f"  OBSERVATION: {first} ... ({len(record['observation'])} chars)")


def run_agent(
    goal: str,
    tools: KnowledgeTools,
    decide: DecideFn | None = None,
    max_steps: int = MAX_STEPS,
    max_llm_calls: int = MAX_LLM_CALLS,
    retry_delay: float = RETRY_DELAY_S,
    allow_write: bool = False,
) -> AgentState:
    state = AgentState(goal=goal)
    decide = decide or partial(get_decision, allow_write=allow_write)

    while not state.finished:
        # EVALUATE (бюджет): ліміти перевіряють до нового виклику LLM
        if state.step >= max_steps:
            stop(state, "max_steps", f"вичерпано ліміт кроків ({max_steps})")
            break
        if state.llm_calls >= max_llm_calls:
            stop(state, "max_llm_calls", f"вичерпано ліміт викликів LLM ({max_llm_calls})")
            break

        state.step += 1
        record: dict = {"step": state.step}
        decision: dict | None = None
        started = time.perf_counter()
        try:
            decision = request_decision(state, decide, max_steps, max_llm_calls, retry_delay)
            if decision is None:
                stop(state, "max_llm_calls", f"вичерпано ліміт викликів LLM ({max_llm_calls})")
                break
            validate_decision(decision, allow_write)  # VALIDATE
            if decision["action"] == "finish":
                searches = sum(r["action"] == "search_knowledge" for r in state.trace)
                check_grounding(decision["arguments"]["answer"], state.observations, searches)
            observation = execute_action(decision, state, tools)  # ACT
            record.update(
                action=decision["action"],
                arguments=decision["arguments"],
                decision_summary=decision.get("decision_summary", ""),
            )
        except DecisionError as exc:
            # Помилка стає спостереженням, і модель отримує шанс виправитися
            observation = f"ERROR: {exc}"
            record.update(action="rejected", arguments=None, decision_summary="", rejected=decision)
        except FatalModelError as exc:
            stop(state, "model_error", f"критична помилка API ({exc})")
            break

        if observation is not None and len(observation) > MAX_OBSERVATION_CHARS:
            observation = observation[:MAX_OBSERVATION_CHARS] + "\n[...truncated]"
        record["observation"] = observation
        record["seconds"] = round(time.perf_counter() - started, 2)
        state.trace.append(record)
        if observation is not None:
            state.observations.append(observation)  # UPDATE STATE
        print_step(record)

    return state
