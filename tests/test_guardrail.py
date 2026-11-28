"""Tests for the Numeric Grounding Guardrail (0% hallucinated numbers)."""
from __future__ import annotations

from llm.guardrail import verify_numeric_grounding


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
