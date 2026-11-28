from types import SimpleNamespace

import pandas as pd
import pytest

from app import backend
from src.explain import render_deterministic_bilingual_explanation
from src.schema import ResolvedSchema


@pytest.fixture
def dashboard_state(monkeypatch):
    state = backend.AppState()
    state.cfg = {"ui": {"risk_high_threshold": 0.7, "risk_medium_threshold": 0.4}}
    state.schema = ResolvedSchema(
        mapping={"asset_id": "asset_id", "date": "date", "asset_type": "asset_type", "workshop": "workshop"},
        fault_classes=["bearing_wear"],
    )
    state.explainer = SimpleNamespace(explain_asset=lambda fact, **options: render_deterministic_bilingual_explanation(fact))
    state.ui_df = pd.DataFrame([
        {"asset_id": f"asset_{index}", "date": "2025-01-10", "asset_type": asset_type,
         "workshop": workshop, "risk_7d": risk, "display_fault_type": "bearing_wear"}
        for index, (workshop, asset_type, risk) in enumerate([
            ("A", "motor", 0.9), ("A", "motor", 0.7), ("A", "motor", 0.4), ("A", "motor", 0.1),
            ("B", "motor", 0.8), ("B", "motor", 0.5), ("C", "pump", 0.95),
        ])
    ])
    monkeypatch.setattr(backend, "STATE", state)
    return state


def test_workshop_summary_counts_all_matching_assets_before_workshop_and_top_k_filters(dashboard_state):
    result = backend.get_overview(date="2025-01-10", workshop="A", asset_type="motor", top_k=1)
    assert result["workshop_summary"] == [
        {"workshop": "A", "critical_count": 2, "elevated_count": 1, "total_monitored": 4},
        {"workshop": "B", "critical_count": 1, "elevated_count": 1, "total_monitored": 2},
    ]
    assert result["risk_thresholds"] == {"critical": 0.7, "elevated": 0.4}
    assert result["kpis"]["total_monitored"] == 4
    assert len(result["top_assets"]) == 1
    assert result["top_assets"][0]["workshop"] == "A"


def test_empty_workshop_retains_other_workshop_choices(dashboard_state):
    result = backend.get_overview(date="2025-01-10", workshop="missing", asset_type="motor", top_k=10)
    assert result["top_assets"] == []
    assert len(result["workshop_summary"]) == 2
    assert result["kpis"]["total_monitored"] == 0


def test_risk_history_preserves_missing_predictions_and_excludes_future(dashboard_state):
    dashboard_state.ui_df = pd.DataFrame([
        {"asset_id": "asset_0", "date": date, "asset_type": "motor", "workshop": "A",
         "risk_7d": risk, "display_fault_type": "bearing_wear"}
        for date, risk in [("2025-01-09", 0.4), ("2025-01-10", 0.7), ("2025-01-11", 0.9)]
    ])
    dashboard_state.hist_df = pd.DataFrame([{"asset_id": "asset_0", "date": "2025-01-08"}])
    history = backend.get_asset_detail("asset_0", date="2025-01-10", window=35, use_llm=False)["history"]
    assert history["dates"] == ["2025-01-08", "2025-01-09", "2025-01-10"]
    assert history["risk_pct"] == [None, 40.0, 70.0]
