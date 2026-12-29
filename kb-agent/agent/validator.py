"""Guardrail: модель пропонує, програма вирішує."""

from .errors import DecisionError

# Білий список дій: (обов'язкові аргументи, необов'язкові)
ALLOWED_ACTIONS: dict[str, tuple[set[str], set[str]]] = {
    "search_knowledge": ({"query"}, {"tag"}),
    "read_note": ({"path"}, set()),
    "finish": ({"answer"}, set()),
}
# write_note дозволено лише з прапорцем main.py --allow-write
WRITE_ACTIONS: dict[str, tuple[set[str], set[str]]] = {"write_note": ({"title", "text"}, set())}


def validate_decision(decision: dict, allow_write: bool = False) -> None:
    """Піднімає DecisionError, якщо рішення не можна передати диспетчеру."""
    actions = ALLOWED_ACTIONS | (WRITE_ACTIONS if allow_write else {})
    action = decision.get("action")
    if not isinstance(action, str) or action not in actions:
        raise DecisionError(f"unknown action: {action!r}")

    arguments = decision.get("arguments")
    if not isinstance(arguments, dict):
        raise DecisionError("arguments must be a JSON object")

    required, optional = actions[action]
    # Модель часто пише "tag": null або "tag": "", коли фільтр не потрібен
    for key in optional & arguments.keys():
        if arguments[key] is None or arguments[key] == "":
            del arguments[key]
    missing = required - arguments.keys()
    if missing:
        raise DecisionError(f"missing arguments for {action}: {sorted(missing)}")
    extra = arguments.keys() - required - optional
    if extra:
        raise DecisionError(f"unexpected arguments for {action}: {sorted(extra)}")
    for key, value in arguments.items():
        if not isinstance(value, str) or not value.strip():
            raise DecisionError(f"argument {key!r} must be a non-empty string")
