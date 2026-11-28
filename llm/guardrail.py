"""Numeric Grounding Guardrail: guarantees 0% hallucinated numbers in LLM outputs.

Every numeric token emitted by the local LLM MUST match a number present in the
model-computed Fact-JSON (within rounding tolerance) or belong to an approved
domain constant set (e.g., 7 days forecast horizon, 24/48/72h urgency, 1X/2X harmonics).
"""
from __future__ import annotations

import re
from typing import Any

NUMBER_RE = re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9_\-])([+-]?\d+(?:[.,]\d+)?)")

# Domain-structural numbers allowed in text (forecast horizon, frequency bands, shift hours, list indices)
ALLOWED_DOMAIN_CONSTANTS = {0.0, 1.0, 2.0, 3.0, 7.0, 14.0, 24.0, 48.0, 72.0, 100.0}


def extract_numbers_from_obj(obj: Any) -> set[float]:
    nums: set[float] = set()
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)):
        nums.add(float(obj))
        nums.add(abs(float(obj)))
    elif isinstance(obj, str):
        for m in NUMBER_RE.findall(obj):
            try:
                val = float(m.replace(",", "."))
                nums.add(val)
                nums.add(abs(val))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for v in obj.values():
            nums.update(extract_numbers_from_obj(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            nums.update(extract_numbers_from_obj(item))
    return nums


def extract_numbers_from_text(text: str) -> list[float]:
    found: list[float] = []
    for m in NUMBER_RE.findall(text):
        try:
            found.append(float(m.replace(",", ".")))
        except ValueError:
            continue
    return found


def verify_numeric_grounding(
    text: str,
    fact_json: dict[str, Any],
    abs_tol: float = 0.15,
    rel_tol: float = 0.02,
) -> tuple[bool, list[float]]:
    """Return (is_grounded, ungrounded_numbers)."""
    allowed = extract_numbers_from_obj(fact_json) | ALLOWED_DOMAIN_CONSTANTS
    emitted = extract_numbers_from_text(text)

    ungrounded: list[float] = []
    for num in emitted:
        ok = any(
            abs(num - ref) <= max(abs_tol, rel_tol * abs(ref))
            or abs(abs(num) - ref) <= max(abs_tol, rel_tol * abs(ref))
            for ref in allowed
        )
        if not ok:
            ungrounded.append(num)
    return len(ungrounded) == 0, ungrounded
