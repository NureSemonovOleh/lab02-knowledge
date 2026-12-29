class DecisionError(Exception):
    """Рішення моделі неможливо виконати: невалідний JSON, невідома дія, хибні аргументи."""


class TransientModelError(Exception):
    """Тимчасова відмова API (429, 5xx): виклик можна повторити в межах MAX_LLM_CALLS."""


class FatalModelError(Exception):
    """Критична відмова API (недійсний ключ, невідома модель): повтор не допоможе."""
