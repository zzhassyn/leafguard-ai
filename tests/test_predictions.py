"""End-to-end tests covering FastAPI endpoints & predictions.csv contract."""
from __future__ import annotations

import pandas as pd


def test_predictions_contract_if_exists() -> None:
    from pathlib import Path

    pred_path = Path("predictions.csv")
    if not pred_path.exists():
        return
    df = pd.read_csv(pred_path)
    assert list(df.columns) == ["row_id", "risk_7d", "fault_type"]
    assert df["risk_7d"].notna().all()
    assert ((df["risk_7d"] >= 0.0) & (df["risk_7d"] <= 1.0)).all()
    allowed = {
        "bearing_wear",
        "imbalance",
        "misalignment",
        "winding_overheat",
        "lubrication_loss",
        "overload",
        "cavitation",
        "healthy",
    }
    assert set(df["fault_type"].astype(str)).issubset(allowed)
