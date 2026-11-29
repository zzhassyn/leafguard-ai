from __future__ import annotations

import pandas as pd
import yaml

from src.error_analysis import load_analysis
from src.train import train_pipeline


def test_training_exports_labeled_oof_and_matching_summary(tmp_path, monkeypatch):
    from src import models_gbdt

    classifier = models_gbdt.LGBMClassifier
    monkeypatch.setattr(
        models_gbdt, "LGBMClassifier",
        lambda **params: classifier(**{**params, "n_estimators": 5, "n_jobs": 1}),
    )
    records = [
        {"row_id": day_index * 5 + asset_index, "asset_id": str(asset_index), "date": date,
         "asset_type": "motor", "fault_7d": ["healthy", "bearing_wear", "lubrication_loss"][(day_index + asset_index) % 3],
         "load_pct": 50.0}
        for day_index, date in enumerate(pd.date_range("2025-01-01", periods=70))
        for asset_index in range(5)
    ]
    training = pd.DataFrame(records)
    training.to_csv(tmp_path / "train.csv", index=False)
    cfg = {
        "seed": 7, "paths": {"artifacts_dir": str(tmp_path / "artifacts")},
        "fault_classes": ["bearing_wear", "lubrication_loss"],
        "validation": {"n_temporal_folds": 2, "embargo_days": 7, "macro_f1_mode": "fault_only"},
        "models": {"use_lgbm": True, "use_catboost": False, "use_xgb": False, "use_temporal_nn": False, "gbdt_seeds": [7]},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    summary = train_pipeline(tmp_path, config_path)
    output_dir = tmp_path / "artifacts"
    oof = pd.read_csv(output_dir / "oof_predictions.csv")
    truth = training.set_index("row_id").loc[oof.row_id, "fault_7d"].to_list()
    assert oof.y_true.to_list() == truth
    assert oof.row_id.is_unique
    assert set(oof.fold) == {0, 1}
    assert oof.is_unseen.any()
    probability_columns = ['p__' + label for label in summary['fault_classes']]
    assert oof[probability_columns].notna().all().all()
    assert (output_dir / 'oof_provenance.json').exists()
    assert (output_dir / 'error_analysis.json').exists()
    assert load_analysis(output_dir / "cv_summary.json")["metrics"] == summary["oof_metrics"]
    assert (output_dir / "model_bundle.joblib").exists()
