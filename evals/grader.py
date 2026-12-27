"""Deterministic grading of the agent's written answer.

No model judges the answer. A numeric case passes when the answer contains the
expected number; a ranking case passes when the expected name is the first of
the candidates the answer mentions. Both checks are simple on purpose, so a
result can be re-checked by reading the answer.

Known limits: a numeric case can pass by coincidence if some other number in
the answer happens to match, and a ranking case fails if the answer mentions a
losing candidate before the winner ("unlike Books, Electronics leads").
"""

from __future__ import annotations

import re

_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}

# A number not glued to a word or handle (so not the 1 in df_1 or the 4 in Q4),
# with optional thousands separators, decimals and a scale suffix.
_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s?(thousand\b|million\b|billion\b|[kKmMbB]\b)?"
)


def extract_numbers(text: str) -> list[float]:
    """Every number written in the text, with 1,234 / 1.2K / 3.4 million expanded."""
    values = []
    for whole, decimals, suffix in _NUMBER.findall(text):
        value = float(whole.replace(",", "") + (decimals or ""))
        values.append(value * _SCALE.get((suffix or "").lower(), 1))
    return values


def number_in_text(text: str, expected: float, exact: bool = False, rel_tol: float = 0.01) -> bool:
    """True if the text states the expected number.

    `exact` is for counts. Otherwise a value within `rel_tol` counts, which
    accepts the rounding people write: 16.8% for 16.77, $1.34M for 1,341,230.
    """
    target = abs(float(expected))
    for value in extract_numbers(text):
        if exact:
            if value == target:
                return True
        elif abs(value - target) <= rel_tol * target:
            return True
    return False


def _normalise(text: str) -> str:
    return text.lower().replace("&", "and")


def first_mentioned(text: str, candidates: list[str]) -> str | None:
    """The candidate the text mentions first, or None if it mentions none."""
    haystack = _normalise(text)
    best: tuple[int, str] | None = None
    for candidate in candidates:
        match = re.search(rf"(?<!\w){re.escape(_normalise(candidate))}(?!\w)", haystack)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), candidate)
    return best[1] if best else None
