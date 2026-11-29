"""Tests for the Numeric Grounding Guardrail (0% hallucinated numbers)."""
from __future__ import annotations

from llm.guardrail import verify_numeric_grounding
import pytest


def test_grounding_accepts_exact_fact_numbers() -> None:
    fact = {
        "asset_id": "M-014",
        "risk_7d_pct": 87.4,
        "load_pct": 64.0,
        "ambient_temp": 15.2,
        "days_since_repair": 112,
        "top_deviations": [
            {
                "name_ru": "Температура подшипника",
                "actual": 86.2,
                "expected_norm": 68.0,
                "delta_abs": 18.2,
                "delta_pct": 26.8,
                "trend_7d": 9.4,
            }
        ],
    }
    good_text = (
        "Риск отказа за 7 дней: 87.4% (нагрузка 64.0%, воздух 15.2°C). "
        "Температура подшипника достигла 86.2°C при норме 68.0°C (+18.2°C / +26.8%, рост за 7 дней +9.4°C)."
    )
    ok, bad = verify_numeric_grounding(good_text, fact)
    assert ok, f"Unexpected ungrounded numbers: {bad}"


def test_grounding_rejects_hallucinated_numbers() -> None:
    fact = {
        "asset_id": "M-014",
        "risk_7d_pct": 87.4,
        "top_deviations": [{"actual": 86.2, "expected_norm": 68.0, "delta_abs": 18.2}],
    }
    bad_text = "Температура подшипника выросла до 125.5°C, а вибрация достигла 19.8 мм/с."
    ok, bad = verify_numeric_grounding(bad_text, fact)
    assert not ok
    assert 125.5 in bad and 19.8 in bad


def test_dates_and_identifiers_do_not_broaden_measurement_tolerance() -> None:
    fact = {"asset_id": "M-2000", "date": "2026-11-29", "risk_7d_pct": 87.4}
    ok, bad = verify_numeric_grounding("Температура 2011°C, давление 2026 бар.", fact)
    assert not ok
    assert bad == [2011.0, 2026.0]
    assert verify_numeric_grounding("M-2000 — 2026-11-29. Риск 87.4%.", fact)[0]


def test_hallucinated_identifier_is_rejected() -> None:
    fact = {"asset_id": "M-014", "date": "2026-11-29", "risk_7d_pct": 87.4}
    assert not verify_numeric_grounding("M-9999: риск 87.4%.", fact)[0]


def test_scientific_notation_is_checked_as_its_actual_value() -> None:
    assert not verify_numeric_grounding("Температура 1e6°C.", {"risk_7d_pct": 87.4})[0]


def test_repeated_thousands_groups_cannot_pass_as_small_domain_constants() -> None:
    fact = {"risk_7d_pct": 87.4}
    for text in ("Температура 1,000,000°C.", "Температура 1.000.000°C."):
        ok, bad = verify_numeric_grounding(text, fact)
        assert not ok
        assert bad == [1000000.0]


def test_decimal_comma_remains_a_decimal_measurement() -> None:
    assert verify_numeric_grounding("Риск 87,4%.", {"risk_7d_pct": 87.4}) == (True, [])


@pytest.mark.parametrize("separator", [" ", "\u00a0", "\u202f"])
def test_grouped_numbers_cannot_hide_unsupported_magnitudes(separator):
    number = separator.join(["1", "000", "000"])
    assert not verify_numeric_grounding(f"Температура {number}°C.", {"risk_7d_pct": 87.4})[0]


@pytest.mark.parametrize("separator", [" ", "\u00a0", "\u202f"])
def test_grouped_numbers_match_the_actual_fact_magnitude(separator):
    assert verify_numeric_grounding(f"Обороты 1{separator}500,5 об/мин.", {"rpm": 1500.5})[0]
