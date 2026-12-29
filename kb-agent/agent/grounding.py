"""Guardrail обґрунтованості: finish дозволено лише після звернення до бази знань.

Правила цитування є в інструкції, але модель може їх проігнорувати, тому найважливіші
дублює код. Чи твердження відповідає змісту джерела, ця перевірка не визначає.
"""

from eval.citations import SOURCE, check_citations

from .errors import DecisionError

NO_CITATIONS = (
    "ERROR: finish rejected: the answer has no [[...]] citations; cite the sources, or repeat "
    "finish unchanged if the notes do not answer the question"
)


def check_grounding(answer: str, observations: list[str], searches: int) -> None:
    if searches == 0:
        raise DecisionError("finish rejected: call search_knowledge first")
    result = check_citations(answer, observations)
    if result["invalid"]:
        raise DecisionError(
            f"finish rejected: sources {result['invalid']} are not in the observations"
        )
    # Знайдені фрагменти можуть не містити відповіді, і посилатися тоді немає на що,
    # тому відповідь без посилань відхиляємо лише один раз
    found = any(SOURCE.search(o) for o in observations)
    if found and not result["cited"] and NO_CITATIONS not in observations:
        raise DecisionError(NO_CITATIONS.removeprefix("ERROR: "))
