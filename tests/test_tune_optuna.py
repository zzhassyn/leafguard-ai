from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from src.schema import resolve_schema
from src.tune_optuna import prepare_folds, predict_fold, run_studies


@pytest.fixture(scope="module")
def tuning_data():
    records = []
    for day_index, date in enumerate(pd.date_range("2025-01-01", periods=85)):
        for asset_index in range(5):
            fault = ["healthy", "bearing_wear", "lubrication_loss", "misalignment"][(day_index + asset_index) % 4]
            records.append({
                "row_id": len(records), "asset_id": f"asset_{asset_index}", "date": date,
                "asset_type": "motor", "fault_7d": fault,
                "load_pct": 50.0 + asset_index, "bearing_temp_mean": 30.0 + 10 * (fault != "healthy") + asset_index,
            })
    frame = pd.DataFrame(records)
    cfg = {
        "seed": 17, "schema": {"healthy_label": "healthy"},
        "fault_classes": ["bearing_wear", "lubrication_loss", "misalignment"],
        "validation": {"n_temporal_folds": 2, "embargo_days": 7, "unseen_asset_fraction": 0.2, "macro_f1_mode": "fault_only"},
        "features": {"rolling_windows": [3, 7]},
    }
    schema = resolve_schema(frame, cfg)
    return frame, cfg, schema, prepare_folds(frame, schema, cfg)


def test_cached_folds_keep_temporal_embargo_and_unseen_assets(tuning_data):
    frame, cfg, schema, prepared = tuning_data
    assert len(prepared) == 2
    for cached in prepared:
        training = frame.iloc[cached.fold.train_idx]
        validation = frame.iloc[cached.fold.val_idx]
        assert validation.date.min() - training.date.max() >= pd.Timedelta(days=7)
        unseen_assets = set(validation.loc[cached.fold.val_is_unseen, "asset_id"])
        assert unseen_assets and unseen_assets.isdisjoint(training.asset_id)
        assert "asset_id" not in cached.X_train.columns
        assert len(cached.X_val) == len(validation)
    changed = frame.copy()
    cutoff = prepared[0].fold.train_end_date
    changed.loc[changed.date > cutoff, "bearing_temp_mean"] = 99999.0
    changed_folds = prepare_folds(changed, schema, cfg)
    pd.testing.assert_frame_equal(prepared[0].X_train, changed_folds[0].X_train)


@pytest.mark.parametrize("family", ["lgbm", "catboost", "xgb"])
def test_real_multiobjective_study_for_each_family(tuning_data, family):
    _, cfg, schema, prepared = tuning_data
    result = run_studies(prepared, schema, cfg, families=[family], n_trials=1, max_rounds=5, threads=1)
    trial = result["families"][family]["pareto_trials"][0]
    assert 0.0 <= trial["ap"] <= 1.0
    assert 0.0 <= trial["macro_f1"] <= 1.0
    assert len(trial["fold_metrics"]) == 2
    assert trial["metrics"]["n_rows"] == sum(len(cached.y_val) for cached in prepared)
    assert "ap_unseen" in trial["metrics"]
    assert trial["params"]


@pytest.mark.parametrize("family", ["lgbm", "catboost", "xgb"])
def test_fold_missing_a_fault_class_still_predicts_all_validation_rows(tuning_data, family):
    from dataclasses import replace

    _, _, schema, prepared = tuning_data
    cached = prepared[0]
    training_labels = cached.y_train.copy()
    training_labels[training_labels == "bearing_wear"] = "healthy"
    sparse = replace(cached, y_train=training_labels)
    risk, faults = predict_fold(sparse, schema, family, {}, max_rounds=5, threads=1)
    assert len(risk) == len(cached.y_val)
    assert np.isfinite(risk).all()
    assert set(faults).issubset({"lubrication_loss", "misalignment"})


@pytest.mark.parametrize("family", ["lgbm", "catboost", "xgb"])
def test_training_without_faults_returns_finite_predictions(tuning_data, family):
    from dataclasses import replace

    _, _, schema, prepared = tuning_data
    sparse = replace(prepared[0], y_train=np.full(len(prepared[0].y_train), "healthy", dtype=object))
    risk, faults = predict_fold(sparse, schema, family, {}, max_rounds=5, threads=1, macro_f1_mode="all_rows")
    assert np.count_nonzero(risk) == 0
    assert set(faults) == {"healthy"}


def test_pipeline_exports_json_with_training_data_only(tuning_data, tmp_path):
    import json

    from src.tune_optuna import tune_pipeline

    frame, cfg, _, _ = tuning_data
    frame.to_csv(tmp_path / "train.csv", index=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    output_path = tmp_path / "results" / "optuna.json"
    result = tune_pipeline(tmp_path, config_path, output_path, families=["lgbm"], n_trials=1, max_rounds=5, threads=1)
    assert json.loads(output_path.read_text(encoding="utf-8"))["families"] == result["families"]
    assert result["folds"][0]["n_unseen"] > 0
    assert result['models']['lgbm_params']['n_estimators'] == 5


def test_no_folds_fails_with_actionable_message(tuning_data):
    frame, cfg, schema, _ = tuning_data
    with pytest.raises(ValueError, match="fold"):
        prepare_folds(frame.iloc[:10], schema, cfg)


def test_fixed_catboost_depth_bag_is_evaluated_without_unused_depth_search(tuning_data, monkeypatch):
    import copy
    from src import tune_optuna
    _, cfg, schema, prepared = tuning_data
    cfg = copy.deepcopy(cfg)
    cfg['models'] = {'catboost_depths': [6, 7, 8]}
    depths = []
    def predict(family, params, training_features, training_labels, validation_features, validation_labels,
                n_classes, risk_head, seed, max_rounds, stopping_rounds, threads):
        depths.append(params['depth'])
        assert max_rounds == 7
        return np.full((len(validation_features), n_classes), 1 / n_classes)
    monkeypatch.setattr(tune_optuna, '_predict_probabilities', predict)
    result = run_studies(prepared, schema, cfg, families=['catboost'], n_trials=1, max_rounds=7, threads=1)
    assert set(depths) == {6, 7, 8}
    assert 'depth' not in result['families']['catboost']['trials'][0]['params']
    models, _ = tune_optuna.select_best_parameters(result)
    assert models['catboost_params']['iterations'] == 7
