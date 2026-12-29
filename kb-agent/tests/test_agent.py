"""Валідатор, цикл і перевірка посилань; рішення моделі підміняє сценарій."""

import pytest

from agent.errors import DecisionError, FatalModelError, TransientModelError
from agent.loop import MAX_OBSERVATION_CHARS, run_agent
from agent.reasoning import parse_decision
from agent.validator import validate_decision
from eval.citations import check_citations


def scripted(*items):
    queue = iter(items)

    def decide(goal, observations, step, max_steps):
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return item

    return decide


def search(query="помел зерна для френч-пресу"):
    return {"action": "search_knowledge", "arguments": {"query": query}}


def finish(answer="Зерна мелють грубо [[Кава#Помел]]."):
    return {"action": "finish", "arguments": {"answer": answer}}


@pytest.mark.parametrize(
    "decision",
    [
        {"action": "delete_note", "arguments": {}},
        {"action": "write_note", "arguments": {"title": "a", "text": "b"}},  # без --allow-write
        {"action": ["finish"], "arguments": {}},
        {"action": "finish"},
        {"action": "search_knowledge", "arguments": {}},
        {"action": "search_knowledge", "arguments": {"query": " "}},
        {"action": "search_knowledge", "arguments": {"query": "a", "k": 50}},
        {"action": "search_knowledge", "arguments": {"query": "a", "tag": 5}},
    ],
)
def test_validator_rejects(decision):
    with pytest.raises(DecisionError):
        validate_decision(decision)


def test_validator_drops_empty_optional_argument():
    decision = {"action": "search_knowledge", "arguments": {"query": "a", "tag": None}}
    validate_decision(decision)
    assert decision["arguments"] == {"query": "a"}


@pytest.mark.parametrize("text", ["not json", "[]", None])
def test_parse_decision_rejects(text):
    with pytest.raises(DecisionError):
        parse_decision(text)


def test_search_read_finish(tools):
    read = {"action": "read_note", "arguments": {"path": "Напої/Кава.md"}}
    state = run_agent("Який помел?", tools, scripted(search(), read, finish()))
    assert (state.stop_reason, state.step, state.llm_calls) == ("finish", 3, 3)
    assert [r["action"] for r in state.trace] == ["search_knowledge", "read_note", "finish"]
    assert check_citations(state.final_answer, state.observations)["grounded"]


def test_unknown_action_becomes_observation(tools):
    bad = {"action": "rm_rf", "arguments": {}}
    state = run_agent("Тест", tools, scripted(bad, search(), finish()))
    assert state.observations[0] == "ERROR: unknown action: 'rm_rf'"
    assert state.stop_reason == "finish"


def test_stops_at_max_steps(tools):
    state = run_agent("Зациклитися", tools, lambda *_: search(), max_steps=3)
    assert (state.stop_reason, state.step) == ("max_steps", 3)


def test_transient_errors_are_limited(tools):
    def unavailable(*_):
        raise TransientModelError("HTTP 503")

    state = run_agent("Тест", tools, unavailable, max_llm_calls=4, retry_delay=0)
    assert (state.stop_reason, state.step, state.llm_calls) == ("max_llm_calls", 1, 4)


def test_fatal_error_stops(tools):
    state = run_agent("Тест", tools, scripted(FatalModelError("HTTP 404")))
    assert state.stop_reason == "model_error"


def test_finish_without_search_is_rejected(tools):
    state = run_agent("Тест", tools, scripted(finish(), search(), finish()))
    assert "call search_knowledge first" in state.observations[0]
    assert state.step == 3


def test_invented_citation_is_rejected(tools):
    state = run_agent("Тест", tools, scripted(search(), finish("Так [[Какао#Рецепт]]."), finish()))
    assert "Какао#Рецепт" in state.observations[1]
    assert state.stop_reason == "finish"


def test_answer_without_citations_is_rejected_once(tools):
    no_answer = finish("У базі знань немає відповіді.")
    state = run_agent("Тест", tools, scripted(search(), no_answer, no_answer))
    assert "no [[...]] citations" in state.observations[1]
    assert (state.stop_reason, state.step) == ("finish", 3)


def test_long_observation_is_truncated(tools, monkeypatch):
    monkeypatch.setattr(tools, "search_knowledge", lambda query, tag=None: "x" * 10_000)
    state = run_agent("Тест", tools, scripted(search(), finish("Нічого немає.")))
    assert len(state.observations[0]) < MAX_OBSERVATION_CHARS + 20


def test_check_citations():
    seen = ['<fragment source="[[Кава#Помел]]" path="x" distance="0.1">\nтекст\n</fragment>']
    assert check_citations("А [[Кава#Помел]], [[Кава]].", seen)["grounded"]
    assert check_citations("А [[Чай]].", seen)["invalid"] == ["Чай"]
    assert not check_citations("Без посилань.", seen)["grounded"]
