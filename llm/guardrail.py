"""Check numeric grounding against fact values and approved domain constants.

Every numeric token emitted by the local LLM MUST match a number present in the
model-computed Fact-JSON (within rounding tolerance) or belong to an approved
domain constant set (e.g., 7 days forecast horizon, 24/48/72h urgency, 1X/2X harmonics).
"""
from __future__ import annotations

import re
import math
from typing import Any

NUMBER_RE = re.compile(r"([+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)")
GROUPED_NUMBER_RE = re.compile(r"(?<![\d.,])[+-]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?(?:[eE][+-]?\d+)?(?!\d)")
REPEATED_COMMA_GROUP_RE = re.compile(r"(?<![\d.,])[+-]?\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\d)")
REPEATED_DOT_GROUP_RE = re.compile(r"(?<![\d.,])[+-]?\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?(?:[eE][+-]?\d+)?(?!\d)")


def _normalize_grouped_numbers(text: str) -> str:
    """Read e.g. 1 000 000, 1,000,000, or 1.000.000 as one magnitude, never approved tokens 1, 0, 0."""
    out = GROUPED_NUMBER_RE.sub(lambda match: re.sub(r"[ \u00a0\u202f]", "", match.group()), text)
    out = REPEATED_COMMA_GROUP_RE.sub(lambda match: match.group().replace(",", ""), out)
    out = REPEATED_DOT_GROUP_RE.sub(lambda match: match.group().replace(".", ""), out)
    return out

# Identity numbers must not become approximate measurement references. In
# particular a date year must never authorize measurements near that year.
IDENTITY_KEYS = {"date", "timestamp", "workshop", "asset_type", "asset_type_ru", "asset_type_kk"}


def _is_identity(key: str) -> bool:
    return key in IDENTITY_KEYS or key.endswith(("_id", "_date"))

# Domain-structural numbers allowed in text (forecast horizon, frequency bands, shift hours, list indices)
ALLOWED_DOMAIN_CONSTANTS = {0.0, 1.0, 2.0, 3.0, 7.0, 14.0, 24.0, 48.0, 72.0, 100.0}


def extract_numbers_from_obj(obj: Any) -> set[float]:
    nums: set[float] = set()
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)):
        if math.isfinite(float(obj)):
            nums.add(float(obj))
            nums.add(abs(float(obj)))
    elif isinstance(obj, str):
        for m in NUMBER_RE.findall(_normalize_grouped_numbers(obj)):
            try:
                val = float(m.replace(",", "."))
                if math.isfinite(val):
                    nums.add(val)
                    nums.add(abs(val))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if not _is_identity(str(key)):
                nums.update(extract_numbers_from_obj(value))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            nums.update(extract_numbers_from_obj(item))
    return nums


def extract_numbers_from_text(text: str) -> list[float]:
    found: list[float] = []
    for m in NUMBER_RE.findall(_normalize_grouped_numbers(text)):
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
    # Exact complete IDs/dates may appear in headers. Mask the whole identity,
    # rather than adding its digits to the measurement pool with tolerance.
    checked_text = text
    identities = [str(value) for key, value in fact_json.items()
                  if _is_identity(str(key)) and isinstance(value, str)
                  and any(character.isdigit() for character in value)
                  and not value.replace(".", "", 1).isdigit()]
    for identity in sorted(identities, key=len, reverse=True):
        checked_text = re.sub(r"(?<!\w)" + re.escape(identity) + r"(?!\w)", " ", checked_text)
    emitted = extract_numbers_from_text(checked_text)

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
