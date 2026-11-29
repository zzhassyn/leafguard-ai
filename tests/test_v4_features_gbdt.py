from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import CausalFeatureEngine
from src.models_gbdt import GBDTFoldModels, build_smooth_proximity_target, fit_gbdt_fold, select_snapshot_columns
from src.schema import ResolvedSchema


def _feature_fixture():
    schema = ResolvedSchema(mapping={
        "asset_id": "asset", "asset_type": "type", "date": "day",
        "days_since_repair": "dsr", "bearing_temp_mean": "bearing",
        "winding_temp_mean": "winding", "current": "amps", "nominal_current": "rated",
        "load_pct": "load", "pressure": "pressure", "flow": "flow", "vib_hf": "hf",
    }, extra_numeric_sensors=["oil_temperature_c"])
    n = 18
    df = pd.DataFrame({
        "asset": ["a"] * n, "type": ["pump"] * n,
        "day": pd.date_range("2025-01-01", periods=n), "dsr": np.arange(n),
        "bearing": 40. + np.arange(n) ** 2, "winding": 60. + np.arange(n),
        "amps": np.full(n, 100.), "rated": np.full(n, 100.), "load": np.full(n, 96.),
        "pressure": np.full(n, 5.), "flow": np.full(n, 20.), "hf": np.full(n, 3.),
        "oil_temperature_c": 35. + np.arange(n),
    })
    residuals = pd.DataFrame({f"{prefix}__{col}": df[col].to_numpy() for col in schema.primary_sensor_cols for prefix in ("res", "z")})
    return schema, df, residuals


def test_excursion_acceleration_and_streak_are_causal_calendar_and_repair_aware():
    schema, df, res = _feature_fixture()
    # Missing observations and a calendar gap must break an alarm streak.
    res["z__bearing"] = 3.
    res.loc[2, "z__bearing"] = np.nan
    df.loc[5:, "day"] += pd.Timedelta(days=1)
    df.loc[8:, "dsr"] = np.arange(10)
    engine = CausalFeatureEngine(schema, {}, asset_type_map={"pump": 0})
    full = engine._build_features(df, res, fit_schema=True)
    assert full["res_bearing__days_above_2sigma_streak"].iloc[:10].tolist() == [1., 2., 0., 1., 2., 1., 2., 3., 1., 2.]
    np.testing.assert_allclose(full["res_bearing__excursion_ratio_3_14"].iloc[1], 41. / 40.5)
    np.testing.assert_allclose(full["res_bearing__accel_3_14"], full["res_bearing__slope_3d"] - full["res_bearing__slope_14d"], equal_nan=True)
    prefix = engine._build_features(df.iloc[:12], res.iloc[:12], fit_schema=True)
    pd.testing.assert_frame_equal(prefix, full.iloc[:12])
    assert full["res_bearing__excursion_ratio_3_14"].iloc[8] == 1.


def test_physics_aliases_missing_oil_and_pump_only_separation():
    schema, df, res = _feature_fixture()
    engine = CausalFeatureEngine(schema, {}, asset_type_map={"pump": 0, "gearbox": 1})
    full = engine._build_features(df, res, fit_schema=True)
    assert np.isfinite(full["phys__overload_vs_lube_v4"].iloc[-1])
    assert np.isfinite(full["phys__pump_cav_vs_overload"].iloc[-1])
    sustained_overload = df.copy()
    sustained_overload["load"] = 110.
    sustained_overload["amps"] = 125.
    overloaded = engine._build_features(sustained_overload, res, fit_schema=True)
    assert overloaded["phys__overload_vs_lube_v4"].iloc[-1] > full["phys__overload_vs_lube_v4"].iloc[-1]
    assert overloaded["phys__pump_cav_vs_overload"].iloc[-1] < full["phys__pump_cav_vs_overload"].iloc[-1]
    cav_res = res.copy()
    cav_res[["z__pressure", "z__flow"]] = -3.
    cav_res["z__hf"] = 5.
    cavitating = engine._build_features(df, cav_res, fit_schema=True)
    assert cavitating["phys__pump_cav_vs_overload"].iloc[-1] > full["phys__pump_cav_vs_overload"].iloc[-1]
    gearbox = df.copy()
    gearbox["type"] = "gearbox"
    gearbox = gearbox.drop(columns=["oil_temperature_c", "winding", "amps", "rated", "pressure", "flow"])
    sparse = engine._build_features(gearbox, res.drop(columns=[c for c in res if "oil_" in c]), fit_schema=True)
    assert sparse["phys__overload_vs_lube_v4"].isna().all()
    assert sparse["phys__pump_cav_vs_overload"].isna().all()
    snap = select_snapshot_columns(full.columns.tolist())
    assert "phys__overload_vs_lube_v4" not in snap
    assert "phys__pump_cav_vs_overload" not in snap
    assert "res_bearing__days_above_2sigma_streak" not in snap


def _training_fixture():
    # Only 40 physically valid pump rows; the old small-group fallback leaked motor rows.
    n = 80
    X = pd.DataFrame({"signal": np.tile(np.arange(40), 2), "raw__load": np.arange(n)})
    labels = np.full(n, "healthy", dtype=object)
    labels[24:40] = "cavitation"
    labels[64:80] = "bearing_wear"
    schema = ResolvedSchema(mapping={"asset_id": "asset", "date": "day", "asset_type": "type", "days_since_repair": "dsr"}, fault_classes=["cavitation", "bearing_wear"])
    meta = pd.DataFrame({"asset": ["pump"] * 40 + ["motor"] * 40, "type": ["pump"] * 40 + ["motor"] * 40, "day": list(pd.date_range("2025-01-01", periods=40)) * 2, "dsr": list(range(40)) * 2})
    return X, labels, schema, meta


def test_all_lgbm_heads_bag_seeds_without_outer_label_selection():
    X, labels, schema, meta = _training_fixture()
    cfg = {"models": {"seeds": [2, 3], "use_catboost": False, "use_xgb": False,
                      "lgbm": {"n_estimators": 3, "n_jobs": 1, "min_child_samples": 2, "subsample": 1.}}}
    bundle = fit_gbdt_fold(X, labels, X, labels, schema, cfg, train_df_meta=meta)
    assert all(len(models) == (4 if name == "lgbm_prox" else 2) for name, models in bundle.risk_models.items())
    assert len(bundle.fault_cond_models["lgbm"]) == 2
    assert len(bundle.fault_joint_models["lgbm_joint"]) == 2
    assert len(bundle.ovr_fault_models["cavitation"]) == 2
    assert bundle.ovr_fault_asset_types["cavitation"] == ["pump"]
    # Every specialist sees the compatible 40 rows, never the old all-type fallback.
    assert bundle.ovr_fault_models["cavitation"][0].booster_.dump_model()["tree_info"][0]["tree_structure"]["internal_count"] == 40
    different_labels = np.full(len(labels), "unseen_outer_label", dtype=object)
    again = fit_gbdt_fold(X, labels, X, different_labels, schema, cfg, train_df_meta=meta)
    for name, pred in bundle.predict_risk_by_family(X).items():
        np.testing.assert_allclose(pred, again.predict_risk_by_family(X)[name])
    risks = bundle.predict_ovr_fault_risks(X, meta.type, {})
    assert np.all(risks[40:, 0] == 1e-5)


def test_gpu_catboost_falls_back_to_cpu_and_bags_depths(monkeypatch):
    from src import models_gbdt
    from catboost import CatBoostClassifier, CatBoostRegressor
    X, labels, schema, meta = _training_fixture()
    gpu_calls = []
    class MissingGPU:
        def fit(self, *args, **kwargs):
            raise RuntimeError("CUDA driver unavailable")
    def constructor(real):
        def create(**params):
            if params.get("task_type") == "GPU":
                assert "rsm" not in params
                gpu_calls.append(params)
                return MissingGPU()
            return real(**params)
        return create
    monkeypatch.setattr(models_gbdt, "CatBoostClassifier", constructor(CatBoostClassifier))
    monkeypatch.setattr(models_gbdt, "CatBoostRegressor", constructor(CatBoostRegressor))
    cfg = {"models": {"gbdt_seeds": [2, 3], "use_lgbm": False, "use_xgb": False,
                      "catboost_depths": [6, 7, 8], "catboost": {"task_type": "GPU", "iterations": 2, "thread_count": 1}}}
    bundle = fit_gbdt_fold(X, labels, None, None, schema, cfg, train_df_meta=meta)
    assert len(gpu_calls) >= 6
    assert len(bundle.risk_models["catboost"]) == 6
    assert {m.get_params()["depth"] for m in bundle.risk_models["catboost"]} == {6, 7, 8}
    assert all(m.get_params()["task_type"] == "CPU" for m in bundle.risk_models["catboost"])
    assert np.isfinite(bundle.predict_risk_by_family(X)["catboost"]).all()


def test_legacy_single_ovr_estimator_remains_predictable():
    class LegacyModel:
        def predict(self, X):
            return np.full(len(X), .6)
    bundle = GBDTFoldModels(fault_classes=["cavitation"], ovr_fault_models={"cavitation": LegacyModel()})
    np.testing.assert_allclose(bundle.predict_ovr_fault_risks(pd.DataFrame({"x": [1, 2]}), ["pump", "pump"], {}), .6)


def test_xgb_missing_middle_fault_class_preserves_global_probability_columns():
    X, labels, schema, _ = _training_fixture()
    schema.fault_classes = ["cavitation", "unobserved_fault", "bearing_wear"]
    cfg = {"models": {"gbdt_seeds": [3], "use_lgbm": False, "use_catboost": False,
                      "xgb_params": {"n_estimators": 3, "n_jobs": 1, "min_child_weight": 1}}}
    bundle = fit_gbdt_fold(X, labels, None, None, schema, cfg)
    probs = bundle.predict_fault_cond_by_family(X)["xgb"]
    assert probs.shape == (80, 3)
    assert np.all(probs[:, 1] == 0)
    np.testing.assert_allclose(probs.sum(axis=1), 1., atol=1e-6)


def test_xgb_cuda_request_retries_only_hardware_failures(monkeypatch):
    from src import models_gbdt
    from xgboost import XGBClassifier
    X, labels, schema, _ = _training_fixture()
    devices = []
    class MissingGPU:
        def fit(self, *args, **kwargs):
            raise RuntimeError("CUDA device unavailable")
    def create(**params):
        devices.append(params.get("device"))
        assert params["tree_method"] == "hist"
        return MissingGPU() if params.get("device") == "cuda" else XGBClassifier(**params)
    monkeypatch.setattr(models_gbdt, "XGBClassifier", create)
    cfg = {"models": {"use_lgbm": False, "use_catboost": False,
                      "xgb_params": {"device": "cuda", "n_estimators": 2, "n_jobs": 1}}}
    bundle = fit_gbdt_fold(X, labels, None, None, schema, cfg)
    assert devices[:2] == ["cuda", "cpu"]
    assert np.isfinite(bundle.predict_risk_by_family(X)["xgb"]).all()


def test_singleton_training_labels_have_defined_risk_and_fault_probabilities():
    X, labels, schema, _ = _training_fixture()
    cfg = {"models": {"use_catboost": False, "use_xgb": False}}
    healthy = fit_gbdt_fold(X, np.full(len(labels), "healthy"), None, None, schema, cfg)
    assert healthy.predict_risk_by_family(X)
    for probability in healthy.predict_risk_by_family(X).values():
        np.testing.assert_allclose(probability, 0.)
    single_fault = fit_gbdt_fold(X, np.full(len(labels), "cavitation"), None, None, schema, cfg)
    assert single_fault.predict_fault_cond_by_family(X)
    for probability in single_fault.predict_fault_cond_by_family(X).values():
        np.testing.assert_allclose(probability, np.tile([1., 0.], (len(X), 1)))


def test_lgbm_missing_middle_fault_class_preserves_global_probability_columns():
    X, labels, schema, _ = _training_fixture()
    schema.fault_classes = ["cavitation", "unobserved_fault", "bearing_wear"]
    cfg = {"models": {"use_catboost": False, "use_xgb": False,
                      "lgbm_params": {"n_estimators": 3, "n_jobs": 1, "min_child_samples": 2}}}
    bundle = fit_gbdt_fold(X, labels, None, None, schema, cfg)
    probs = bundle.predict_fault_cond_by_family(X)["lgbm"]
    assert probs.shape == (80, 3)
    assert np.all(probs[:, 1] == 0)
    np.testing.assert_allclose(probs.sum(axis=1), 1., atol=1e-6)
    joint = bundle.predict_fault_joint_cond_by_family(X)["lgbm_joint"]
    assert np.all(joint[:, 1] == 0)
    np.testing.assert_allclose(joint.sum(axis=1), 1., atol=1e-6)


def test_censored_proximity_does_not_invent_a_failure_date_or_cross_gaps_and_repairs():
    schema = ResolvedSchema(mapping={"asset_id": "asset", "date": "day", "days_since_repair": "dsr"})
    frame = pd.DataFrame({"asset": ["a"] * 8,
        "day": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-04", "2025-01-05", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]),
        "dsr": [10, 11, 13, 14, 0, 1, 2, 3]})
    labels = np.array(["healthy", "bearing", "healthy", "bearing", "healthy", "healthy", "bearing", "bearing"])
    proximity, hard_neg = build_smooth_proximity_target(frame, labels, schema, sharp=True)
    # Day2's next observation is separated by a gap; its end is unobserved.
    np.testing.assert_allclose(proximity[[1, 6, 7]], [.82, .82, .82])
    # Day5 has an observed next-day repair, so its endpoint is confirmed.
    assert proximity[3] == 1.
    # A later episode's negative ramp cannot alter a preceding positive episode.
    assert not hard_neg[labels != "healthy"].any()
    # Calendar gaps stop the earlier episode's pre-onset ramp.
    isolated = frame.iloc[[0, 3]].copy()
    isolated_labels = np.array(["healthy", "bearing"])
    isolated_target, isolated_hard_neg = build_smooth_proximity_target(isolated, isolated_labels, schema, sharp=True)
    assert isolated_target[0] == 0. and not isolated_hard_neg[0]


def test_missing_repair_age_does_not_confirm_a_censored_failure_endpoint():
    schema = ResolvedSchema(mapping={"asset_id": "asset", "date": "day", "days_since_repair": "dsr"})
    frame = pd.DataFrame({"asset": ["a"] * 3, "day": pd.date_range("2025-01-01", periods=3), "dsr": [10., np.nan, 12.]})
    target, _ = build_smooth_proximity_target(frame, np.array(["bearing"] * 3), schema, sharp=True)
    np.testing.assert_allclose(target, [.82, .82, .82])
