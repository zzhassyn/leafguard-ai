from __future__ import annotations

from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd

from src.predict import _save_ui_bundle
from src.schema import ResolvedSchema


def test_wide_ui_cache_preserves_values_without_fragmentation(tmp_path):
    schema = ResolvedSchema(
        mapping={"asset_id": "asset_id", "date": "date", "bearing_temp_mean": "temperature", "load_pct": "load"},
        fault_classes=["bearing_wear", "lubrication_loss"],
    )
    raw = pd.DataFrame({"asset_id": ["second", "first"], "date": ["2025-01-02", "2025-01-01"], "temperature": [22, 11], "load": [50, 60]}, index=[8, 3])
    predictions = pd.DataFrame({"row_id": [12, 10], "risk_7d": [0.8, 0.1], "fault_type": ["bearing_wear", "lubrication_loss"]})
    residuals = pd.DataFrame({f"res_{column}": [float(column), float(column + 1)] for column in range(130)}, index=[8, 3])
    features = pd.DataFrame({"res_temperature__slope_7d": [3.0, 4.0]})
    bundle = {"cfg": {}, "gbdt_models": SimpleNamespace(risk_models={}), "feature_engine": SimpleNamespace(residual_model=SimpleNamespace(transform=lambda frame: residuals))}
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        _save_ui_bundle(raw, features, residuals, predictions, np.array([[0.9, 0.1], [0.2, 0.8]]), bundle, schema, tmp_path, raw)
    saved = pd.read_parquet(tmp_path / "ui_bundle.parquet")
    assert list(saved.asset_id) == ["second", "first"]
    assert list(saved.temperature) == [22.0, 11.0]
    assert saved.res_129.dtype == np.float32
    assert list(saved.display_fault_type) == ["bearing_wear", "healthy"]
    assert list(saved.res_temperature__slope_7d) == [3.0, 4.0]
    history = pd.read_parquet(tmp_path / "ui_history_tail.parquet")
    assert list(history.res_129) == [129.0, 130.0]
