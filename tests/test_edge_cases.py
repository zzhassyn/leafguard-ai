from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from threadpoolctl import threadpool_limits

from src.features import CausalFeatureEngine
from src.models_nn import build_causal_sequences, select_sequence_columns
from src.residuals import CounterfactualResidualModel
from src.schema import merge_assets, resolve_schema
from src.validation import make_temporal_unseen_folds


@pytest.fixture(scope="module", autouse=True)
def limit_native_threads():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def training_data():
    records = [
        {
            "row_id": asset_index * 1000 + day_index,
            "asset_id": asset_index,
            "date": date,
            "asset_type": "pump",
            "workshop": f"shop-{asset_index}",
            "commission_date": "2020-01-01",
            "nominal_power_kw": 100.0,
            "days_since_repair": day_index,
            "load_pct": 50.0 + day_index % 10,
            "bearing_temp_mean": 40.0 + day_index * 0.3 + asset_index,
            "vib_mean": 1.0 + day_index * 0.01 + asset_index * 0.1,
            "pressure": 5.0 + day_index * 0.02,
            "flow": 20.0 + day_index * 0.1,
            "fault_7d": "healthy",
        }
        for asset_index in range(3)
        for day_index, date in enumerate(pd.date_range("2025-01-01", periods=40))
    ]
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def fitted_engine(training_data):
    config = {"features": {"rolling_windows": [3, 7]}, "fault_classes": ["bearing_wear"]}
    engine = CausalFeatureEngine(resolve_schema(training_data, config), config)
    features, _ = engine.fit_transform(training_data)
    return engine, features


@pytest.fixture
def test_data(training_data):
    targets = training_data.groupby("asset_id", sort=False).tail(5).copy()
    targets["date"] += pd.Timedelta(days=5)
    targets["days_since_repair"] += 5
    targets["row_id"] += 100
    targets = targets.drop(columns="fault_7d").reset_index(drop=True)
    singleton = targets.iloc[[-1]].copy()
    singleton["asset_id"] = 99
    singleton["row_id"] = 9999
    return pd.concat([targets, singleton], ignore_index=True)


def test_shuffled_test_and_history_preserve_row_identity(training_data, fitted_engine, test_data):
    engine, _ = fitted_engine
    expected_features, expected_residuals = engine.transform(test_data, history_df=training_data)
    shuffled = test_data.sample(frac=1, random_state=12)
    expected_positions = shuffled.index.to_numpy()
    shuffled.index = [7] * len(shuffled)
    actual_features, actual_residuals = engine.transform(
        shuffled, history_df=training_data.sample(frac=1, random_state=15)
    )
    assert actual_features.index.equals(shuffled.index)
    assert actual_residuals.index.equals(shuffled.index)
    assert_frame_equal(actual_features.reset_index(drop=True), expected_features.iloc[expected_positions].reset_index(drop=True))
    assert_frame_equal(actual_residuals.reset_index(drop=True), expected_residuals.iloc[expected_positions].reset_index(drop=True))


def test_single_day_unseen_asset_has_only_one_valid_sequence_step(training_data, fitted_engine, test_data):
    engine, training_features = fitted_engine
    singleton = test_data.loc[test_data.asset_id == 99]
    features, residuals = engine.transform(singleton, history_df=training_data)
    from src.postprocess import compute_causal_obs_days

    assert len(features) == len(residuals) == 1
    assert compute_causal_obs_days(singleton, "asset_id", "date", history_df=training_data)[0] == 0
    sequence_columns = select_sequence_columns(training_features)
    _, mean, std = build_causal_sequences(training_data, training_features, sequence_columns, engine.schema)
    sequences, _, _ = build_causal_sequences(
        singleton, features, sequence_columns, engine.schema, seq_len=7,
        history_df=training_data, history_X=training_features, scaler_mean=mean, scaler_std=std,
    )
    assert sequences.shape == (1, 7, len(sequence_columns) + 1)
    assert np.isfinite(sequences).all()
    np.testing.assert_array_equal(sequences[0, :-1], 0.0)
    np.testing.assert_array_equal(sequences[0, :, -1], [0, 0, 0, 0, 0, 0, 1])


@pytest.mark.parametrize("missing_columns", [["pressure"], ["flow"], ["pressure", "flow"]])
def test_missing_pressure_and_flow_at_inference(fitted_engine, test_data, missing_columns):
    engine, training_features = fitted_engine
    features, _ = engine.transform(test_data.drop(columns=missing_columns))
    assert features.index.equals(test_data.index)
    assert features.columns.equals(training_features.columns)
    assert not np.isinf(features.to_numpy()).any()
    for column in missing_columns:
        assert features[f"raw__{column}"].isna().all()


def test_missing_pressure_and_flow_during_fit(training_data, test_data):
    training = training_data.drop(columns=["pressure", "flow"])
    engine = CausalFeatureEngine(resolve_schema(training, {}), {})
    training_features, _ = engine.fit_transform(training)
    features, _ = engine.transform(test_data.drop(columns=["pressure", "flow"]), history_df=training)
    assert features.columns.equals(training_features.columns)
    assert "phys__cavitation_drop" not in features


@pytest.mark.parametrize("metadata_was_fitted", [False, True])
def test_missing_assets_csv(tmp_path, training_data, fitted_engine, test_data, metadata_was_fitted):
    metadata_columns = ["asset_type", "workshop", "commission_date", "nominal_power_kw"]
    training_data.drop(columns=metadata_columns).to_csv(tmp_path / "train.csv", index=False)
    test_data.drop(columns=metadata_columns).to_csv(tmp_path / "test.csv", index=False)
    assets_path = tmp_path / "assets.csv"
    assert not assets_path.exists()
    assets = pd.read_csv(assets_path) if assets_path.exists() else None
    training = merge_assets(pd.read_csv(tmp_path / "train.csv"), assets, {})
    targets = merge_assets(pd.read_csv(tmp_path / "test.csv"), assets, {})
    if metadata_was_fitted:
        engine, training_features = fitted_engine
    else:
        engine = CausalFeatureEngine(resolve_schema(training, {}), {})
        training_features, _ = engine.fit_transform(training)
    features, residuals = engine.transform(targets, history_df=training)
    assert len(features) == len(residuals) == len(targets)
    assert features.columns.equals(training_features.columns)


def test_missing_age_does_not_depend_on_future_metadata(fitted_engine, test_data):
    engine, _ = fitted_engine
    targets = test_data.copy()
    targets.loc[0, "commission_date"] = None
    expected = engine.residual_model._build_context_matrix(targets)
    changed = targets.copy()
    future = changed.date > changed.date.min()
    changed.loc[future, "commission_date"] = "1900-01-01"
    actual = engine.residual_model._build_context_matrix(changed)
    assert_frame_equal(actual.loc[~future], expected.loc[~future])
    alone = engine.residual_model._build_context_matrix(targets.iloc[[0]])
    assert_frame_equal(alone, expected.iloc[[0]])


def test_future_dropout_does_not_create_past_features(training_data, test_data):
    training = training_data.copy()
    training.loc[3, "bearing_temp_mean"] = np.nan
    engine = CausalFeatureEngine(resolve_schema(training, {}), {})
    engine.fit_transform(training)
    expected, _ = engine.transform(test_data)
    corrupted = test_data.copy()
    future = corrupted.date > corrupted.date.min()
    corrupted.loc[future, "bearing_temp_mean"] = np.nan
    actual, _ = engine.transform(corrupted)
    assert_frame_equal(actual.loc[~future], expected.loc[~future])


def test_single_training_asset_does_not_crash_group_cross_fit(training_data):
    training = training_data.copy()
    training["asset_id"] = 1
    training["date"] = pd.date_range("2025-01-01", periods=len(training))
    model = CounterfactualResidualModel(resolve_schema(training, {}))
    residuals = model.fit_transform_train(training)
    assert len(residuals) == len(training)
    assert np.isfinite(residuals.to_numpy()).all()
    assert "res__bearing_temp_mean" in residuals


def test_asset_ids_and_labels_are_not_model_inputs(training_data, fitted_engine, test_data):
    engine, training_features = fitted_engine
    expected, _ = engine.transform(test_data, history_df=training_data)
    changed = test_data.copy()
    history = training_data.copy()
    changed["asset_id"] = 10000 - changed.asset_id
    history["asset_id"] = 10000 - history.asset_id
    changed["row_id"] = -changed.row_id
    changed["fault_7d"] = "bearing_wear"
    history["fault_7d"] = "bearing_wear"
    actual, _ = engine.transform(changed, history_df=history)
    assert_frame_equal(actual, expected)
    for column in training_features.columns:
        assert not any(identifier in column for identifier in ("asset_id", "row_id", "fault_7d", "workshop"))
    assert not any("asset_id" in column for column in select_sequence_columns(training_features))


def test_shuffled_sequences_preserve_rows_and_exclude_future_history(training_data, fitted_engine, test_data):
    engine, training_features = fitted_engine
    features, _ = engine.transform(test_data, history_df=training_data)
    columns = select_sequence_columns(training_features)
    _, mean, std = build_causal_sequences(training_data, training_features, columns, engine.schema)
    expected, _, _ = build_causal_sequences(
        test_data, features, columns, engine.schema, seq_len=7,
        history_df=training_data, history_X=training_features, scaler_mean=mean, scaler_std=std,
    )
    positions = np.random.default_rng(14).permutation(len(test_data))
    future_history = training_data.copy()
    future_history["date"] = test_data.date.max() + pd.Timedelta(days=1)
    extended_history = pd.concat([future_history, training_data], ignore_index=True)
    extended_features = pd.concat([training_features * 1000, training_features], ignore_index=True)
    actual, _, _ = build_causal_sequences(
        test_data.iloc[positions], features.iloc[positions], columns, engine.schema, seq_len=7,
        history_df=extended_history, history_X=extended_features, scaler_mean=mean, scaler_std=std,
    )
    np.testing.assert_array_equal(actual, expected[positions])


def test_non_numeric_repair_age_does_not_crash_sequences(training_data, fitted_engine):
    engine, features = fitted_engine
    metadata = training_data.copy()
    metadata["days_since_repair"] = metadata.days_since_repair.astype(str)
    metadata.loc[4, "days_since_repair"] = "unknown"
    columns = select_sequence_columns(features)
    sequences, _, _ = build_causal_sequences(metadata, features, columns, engine.schema, seq_len=7)
    assert np.isfinite(sequences).all()


def test_empty_inference_preserves_feature_contract(fitted_engine, test_data):
    engine, training_features = fitted_engine
    features, residuals = engine.transform(test_data.iloc[:0])
    assert features.empty and residuals.empty
    assert features.columns.equals(training_features.columns)


def test_sequence_fallback_excludes_identifiers_and_targets():
    features = pd.DataFrame({
        "asset_id": [101, 102], "equipment_id": [101, 102], "row_id": [1, 2],
        "fault_7d": [0, 1], "workshop": [1, 2], "sensor": [1.0, 2.0],
    })
    assert select_sequence_columns(features) == ["sensor"]


@pytest.mark.parametrize("partial_scaler", [False, True])
def test_inference_sequences_require_complete_training_scalers(training_data, fitted_engine, test_data, partial_scaler):
    engine, training_features = fitted_engine
    features, _ = engine.transform(test_data)
    columns = select_sequence_columns(training_features)
    with pytest.raises(ValueError, match="scaler"):
        build_causal_sequences(
            test_data, features, columns, engine.schema,
            history_df=training_data, history_X=training_features,
            scaler_mean=np.zeros(len(columns)) if partial_scaler else None,
        )


def validation_data():
    return pd.DataFrame([
        {"row_id": day_index * 8 + asset_index, "asset_id": asset_index,
         "date": date, "fault_7d": "healthy"}
        for day_index, date in enumerate(pd.date_range("2025-01-01", periods=100))
        for asset_index in range(8)
    ])


@pytest.mark.parametrize("embargo_days", [0, 7])
def test_validation_embargo_excludes_target_horizon_endpoint(embargo_days):
    training = validation_data()
    folds = make_temporal_unseen_folds(training, resolve_schema(training, {}), n_folds=3, embargo_days=embargo_days)
    assert folds
    for fold in folds:
        latest_training = training.iloc[fold.train_idx].date.max()
        earliest_validation = training.iloc[fold.val_idx].date.min()
        assert latest_training + pd.Timedelta(days=embargo_days) < earliest_validation
        assert not np.intersect1d(fold.train_idx, fold.val_idx).size


def test_validation_flags_naturally_new_assets_and_is_shuffle_invariant():
    training = validation_data()
    new_assets = training.loc[training.date >= "2025-03-01"].copy()
    new_assets["asset_id"] += 100
    new_assets["row_id"] += 10000
    training = pd.concat([training, new_assets], ignore_index=True)
    schema = resolve_schema(training, {})
    folds = make_temporal_unseen_folds(training, schema, n_folds=3)
    shuffled = training.sample(frac=1, random_state=5).reset_index(drop=True)
    shuffled_folds = make_temporal_unseen_folds(shuffled, schema, n_folds=3)
    assert len(folds) == len(shuffled_folds) > 0
    for fold, shuffled_fold in zip(folds, shuffled_folds):
        known_assets = set(training.iloc[fold.train_idx].asset_id)
        validation = training.iloc[fold.val_idx]
        np.testing.assert_array_equal(fold.val_is_unseen, ~validation.asset_id.isin(known_assets))
        assert set(validation.row_id) == set(shuffled.iloc[shuffled_fold.val_idx].row_id)
        assert set(training.iloc[fold.train_idx].row_id) == set(shuffled.iloc[shuffled_fold.train_idx].row_id)


@pytest.mark.parametrize("kwargs", [{"n_folds": 0}, {"embargo_days": -1}, {"unseen_fraction": -0.1}, {"unseen_fraction": 1.1}])
def test_invalid_cv_configuration_fails_explicitly(kwargs):
    training = validation_data()
    with pytest.raises(ValueError):
        make_temporal_unseen_folds(training, resolve_schema(training, {}), **kwargs)


@pytest.mark.parametrize("alias", ["equipment_id", "sample_id", "label", "shop"])
def test_duplicate_identifier_aliases_never_become_sensor_features(training_data, alias):
    training = training_data.assign(**{alias: np.arange(len(training_data))})
    schema = resolve_schema(training, {})
    assert alias not in schema.primary_sensor_cols
    engine = CausalFeatureEngine(schema, {})
    features, _ = engine.fit_transform(training)
    targets = training.iloc[-2:].copy()
    expected, _ = engine.transform(targets)
    targets[alias] = -99999
    actual, _ = engine.transform(targets)
    assert_frame_equal(actual, expected)
    assert not any(alias in column for column in features)


@pytest.mark.parametrize("identifier", ["z__equipment_id", "res__asset_id", "exp__row_id", "res__asset_id_ffill", "res_asset_id__mean_7d"])
def test_sequence_selection_rejects_derived_identifier_channels(identifier):
    features = pd.DataFrame({identifier: [1., 2.], "sensor": [3., 4.]})
    assert select_sequence_columns(features) == ["sensor"]


def test_residual_fit_without_any_operating_context(training_data):
    training = training_data[["asset_id", "date", "bearing_temp_mean", "fault_7d"]]
    model = CounterfactualResidualModel(resolve_schema(training, {}))
    residuals = model.fit_transform_train(training)
    assert "res__bearing_temp_mean" in residuals
    assert np.isfinite(residuals.to_numpy()).all()
    singleton = training.iloc[[-1]].drop(columns="fault_7d").assign(asset_id=999)
    assert np.isfinite(model.transform(singleton).to_numpy()).all()


def test_residual_refit_does_not_reuse_previous_training_partition(training_data):
    model = CounterfactualResidualModel(resolve_schema(training_data, {}))
    model.fit_transform_train(training_data)
    smaller_partition = training_data.iloc[:20]
    model.fit_transform_train(smaller_partition)
    fresh = CounterfactualResidualModel(model.schema)
    fresh.fit_transform_train(smaller_partition)
    assert_frame_equal(model.transform(smaller_partition), fresh.transform(smaller_partition))


@pytest.mark.parametrize("asset_types", [False, True])
@pytest.mark.parametrize("fraction, expected_unseen", [(0., 0), (.5, 4), (.75, 6)])
def test_cv_honors_requested_unseen_fraction_with_missing_metadata(asset_types, fraction, expected_unseen):
    training = validation_data()
    if asset_types:
        training["asset_type"] = np.nan
    folds = make_temporal_unseen_folds(training, resolve_schema(training, {}), n_folds=4, unseen_fraction=fraction)
    assert folds
    for fold in folds:
        validation = training.iloc[fold.val_idx]
        assert validation.loc[fold.val_is_unseen, "asset_id"].nunique() == expected_unseen
        assert not set(validation.loc[fold.val_is_unseen, "asset_id"]) & set(training.iloc[fold.train_idx].asset_id)


def test_cv_all_assets_unseen_has_no_viable_training_partition():
    training = validation_data()
    assert make_temporal_unseen_folds(training, resolve_schema(training, {}), unseen_fraction=1.) == []


def _small_history_engine(history):
    history = history.assign(fault_7d="healthy")
    engine = CausalFeatureEngine(resolve_schema(history, {}), {})
    engine.fit_transform(history)
    return engine


def test_unrelated_earlier_asset_does_not_truncate_another_assets_past():
    from src.postprocess import compute_causal_obs_days

    history = pd.DataFrame({"asset_id": ["a", "a"], "date": pd.to_datetime(["2025-01-01", "2025-01-02"]), "load_pct": [10., 90.]})
    targets = pd.DataFrame({"asset_id": ["a", "b"], "date": pd.to_datetime(["2025-01-03", "2025-01-02"]), "load_pct": [30., 50.]})
    engine = _small_history_engine(history)
    features, _ = engine.transform(targets, history_df=history)
    assert features.loc[0, "load_pct__mean_3d"] == pytest.approx(130. / 3.)
    np.testing.assert_array_equal(compute_causal_obs_days(targets, "asset_id", "date", history), [2, 0])
    seqs, _, _ = build_causal_sequences(
        targets, targets[["load_pct"]], ["load_pct"], engine.schema, seq_len=3,
        history_df=history, history_X=history[["load_pct"]], scaler_mean=np.zeros(1), scaler_std=np.full(1, 100.),
    )
    np.testing.assert_allclose(seqs[0, :, 0], [.1, .9, .3])
    np.testing.assert_array_equal(seqs[0, :, -1], [1, 1, 1])


def test_partial_history_does_not_drop_sensors_present_in_target(fitted_engine, training_data, test_data):
    engine, _ = fitted_engine
    features, _ = engine.transform(test_data, history_df=training_data.drop(columns="pressure"))
    np.testing.assert_array_equal(features["raw__pressure"], test_data.pressure.astype(np.float32))


@pytest.mark.parametrize("previous_age, current_age, gap", [(5., 7., 10), (np.nan, 0., 1), (5., 2., 10)])
def test_features_and_sequences_isolate_repairs_across_missing_days(previous_age, current_age, gap):
    start = pd.Timestamp("2025-01-01")
    history = pd.DataFrame({"asset_id": ["a"], "date": [start], "days_since_repair": [previous_age], "load_pct": [10.]})
    targets = pd.DataFrame({"asset_id": ["a"], "date": [start + pd.Timedelta(days=gap)], "days_since_repair": [current_age], "load_pct": [90.]})
    engine = _small_history_engine(history)
    features, _ = engine.transform(targets, history_df=history)
    assert features.loc[0, "load_pct__mean_3d"] == 90.
    sequences, _, _ = build_causal_sequences(
        targets, targets[["load_pct"]], ["load_pct"], engine.schema, seq_len=3,
        history_df=history, history_X=history[["load_pct"]], scaler_mean=np.zeros(1), scaler_std=np.full(1, 100.),
    )
    np.testing.assert_array_equal(sequences[0, :, -1], [0, 0, 1])


def test_history_without_repair_column_does_not_hide_target_reset():
    history = pd.DataFrame({"asset_id": ["a"], "date": [pd.Timestamp("2025-01-01")], "load_pct": [10.]})
    targets = pd.DataFrame({"asset_id": ["a", "a"], "date": pd.to_datetime(["2025-01-02", "2025-01-03"]), "days_since_repair": [10, 0], "load_pct": [20., 90.]})
    engine = _small_history_engine(history.assign(days_since_repair=9))
    features, _ = engine.transform(targets, history_df=history)
    assert features.iloc[1]["load_pct__mean_3d"] == 90.
    sequences, _, _ = build_causal_sequences(
        targets, targets[["load_pct"]], ["load_pct"], engine.schema, seq_len=3,
        history_df=history, history_X=history[["load_pct"]], scaler_mean=np.zeros(1), scaler_std=np.full(1, 100.),
    )
    np.testing.assert_array_equal(sequences[1, :, -1], [0, 0, 1])


def test_preventive_repair_cannot_invent_a_failure_or_override_healthy_label():
    from src.models_nn import build_fold_auxiliary_targets

    rows = pd.DataFrame({"asset_id": ["a"] * 9, "date": pd.date_range("2025-01-01", periods=9), "days_since_repair": [10, 11, 12, 0, 1, 2, 3, 4, 0]})
    labels = np.array(["healthy"] + ["wear"] * 7 + ["healthy"], dtype=object)
    auxiliary, masks = build_fold_auxiliary_targets(rows, labels, resolve_schema(rows, {}))
    assert auxiliary["fault_3d"][0] == 0.
    assert masks["fault_3d"][0]
    assert not masks["log_days_to_fault"][:3].any()
    assert not masks["fault_3d"][1:3].any()
    assert masks["log_days_to_fault"][6]
    assert auxiliary["log_days_to_fault"][6] == pytest.approx(np.log1p(1))


def test_missing_sequence_channel_is_neutral_and_cannot_use_future_values(training_data, fitted_engine, test_data):
    engine, training_features = fitted_engine
    columns = ["raw__pressure", "raw__flow"]
    features, _ = engine.transform(test_data)
    sequences, _, _ = build_causal_sequences(
        test_data, features.drop(columns="raw__pressure"), columns, engine.schema,
        scaler_mean=np.zeros(2), scaler_std=np.ones(2),
    )
    assert np.isfinite(sequences).all()
    np.testing.assert_array_equal(sequences[:, :, 0], 0.)


def test_prediction_and_ui_cache_without_fitted_asset_metadata(tmp_path, training_data, fitted_engine, test_data):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from src.models_gbdt import GBDTFoldModels
    from src.postprocess import EnsemblePostProcessor
    from src.predict import predict_dataframe, _save_ui_bundle

    engine, features = fitted_engine
    risk = DummyRegressor(strategy="constant", constant=.25).fit(features, np.zeros(len(features)))
    fault = DummyClassifier(strategy="most_frequent").fit(features, np.zeros(len(features)))
    gbdt = GBDTFoldModels(risk_models={"tiny": [risk]}, fault_cond_models={"tiny": [fault]}, fault_classes=["bearing_wear"])
    postproc = EnsemblePostProcessor(["bearing_wear"], risk_weights={"tiny": 1.}, fault_weights={"tiny_cond": 1.})
    bundle = {"cfg": {}, "schema": engine.schema.to_dict(), "feature_engine": engine, "gbdt_models": gbdt, "postproc": postproc, "mask_map": {}, "nn_model": None}
    targets = test_data.drop(columns=["asset_type", "workshop", "commission_date", "nominal_power_kw"]).sample(frac=1, random_state=8)
    predictions, actual_features, residuals, probabilities = predict_dataframe(targets, bundle, history_df=training_data)
    np.testing.assert_array_equal(predictions.row_id, targets.row_id)
    np.testing.assert_allclose(predictions.risk_7d, .25)
    _save_ui_bundle(targets, actual_features, residuals, predictions, probabilities, bundle, engine.schema, tmp_path)
    ui = pd.read_parquet(tmp_path / "ui_bundle.parquet")
    np.testing.assert_array_equal(ui.row_id, targets.row_id)
    assert ui.asset_type.notna().all()


def test_all_missing_training_sequence_channel_has_finite_scalers_without_warnings():
    import warnings

    metadata = pd.DataFrame({"asset_id": ["a", "a"], "date": pd.date_range("2025-01-01", periods=2)})
    features = pd.DataFrame({"absent": [np.nan, np.nan], "sensor": [2., 4.]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sequences, mean, std = build_causal_sequences(metadata, features, list(features), resolve_schema(metadata, {}))
    np.testing.assert_array_equal(mean, [0., 3.])
    np.testing.assert_array_equal(std, [1., 1.])
    assert np.isfinite(sequences).all()


def test_auxiliary_exact_dates_cannot_cross_reset_after_missing_repair_age():
    from src.models_nn import build_fold_auxiliary_targets

    rows = pd.DataFrame({"asset_id": ["a"] * 5, "date": pd.date_range("2025-01-01", periods=5), "days_since_repair": [10, np.nan, 0, 1, 2]})
    labels = np.array(["wear"] * 4 + ["healthy"], dtype=object)
    auxiliary, masks = build_fold_auxiliary_targets(rows, labels, resolve_schema(rows, {}))
    assert not masks["log_days_to_fault"][:2].any()
    assert masks["log_days_to_fault"][2]
    assert auxiliary["log_days_to_fault"][2] == pytest.approx(np.log1p(1))


@pytest.mark.parametrize("history_dates, previous_ages, target_date, current_age", [
    (["2025-01-01", "2025-01-02"], [100., np.nan], "2025-01-03", 1.),
    (["2025-01-01", "2025-01-08"], [5., np.nan], "2025-01-11", 7.),
    (["2025-01-01", "2025-01-09"], [np.nan, np.nan], "2025-01-10", 2.),
])
def test_missing_repair_counter_cannot_hide_a_later_counter_decrease(history_dates, previous_ages, target_date, current_age):
    history = pd.DataFrame({"asset_id": ["a", "a"], "date": pd.to_datetime(history_dates), "days_since_repair": previous_ages, "load_pct": [10., 20.]})
    targets = pd.DataFrame({"asset_id": ["a"], "date": [pd.Timestamp(target_date)], "days_since_repair": [current_age], "load_pct": [90.]})
    engine = _small_history_engine(history)
    features, _ = engine.transform(targets, history_df=history)
    assert features.loc[0, "load_pct__mean_3d"] == 90.
    sequences, _, _ = build_causal_sequences(
        targets, targets[["load_pct"]], ["load_pct"], engine.schema, seq_len=3,
        history_df=history, history_X=history[["load_pct"]], scaler_mean=np.zeros(1), scaler_std=np.full(1, 100.),
    )
    np.testing.assert_array_equal(sequences[0, :, -1], [0, 0, 1])


@pytest.mark.parametrize("architecture", ["tcn_gru_attention", "transformer", "multiscale_resnet"])
def test_neural_singleton_prediction_is_finite_and_unaffected_by_shuffled_future(architecture, monkeypatch):
    torch = pytest.importorskip("torch")
    from src.models_nn import create_temporal_model, TemporalNNWrapper

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        schema = resolve_schema(pd.DataFrame({"asset_id": ["new"], "date": ["2025-01-01"]}), {"fault_classes": ["wear"]})
        model = create_temporal_model(architecture, 3, 1, hidden_dim=8, dropout=0.)
        wrapper = TemporalNNWrapper(["raw__pressure", "raw__flow"], 7, np.zeros(2), np.ones(2), ["wear"], model.state_dict(), 3, 8, architecture, 0.)
        metadata = pd.DataFrame({"asset_id": ["new", "new"], "date": pd.to_datetime(["2025-01-02", "2025-01-01"])})
        features = pd.DataFrame({"raw__flow": [100000., np.nan]})
        alone = wrapper.predict(metadata.iloc[[1]], features.iloc[[1]], schema)
        shuffled = wrapper.predict(metadata, features, schema)
        assert np.isfinite(alone[0]).all() and np.isfinite(alone[1]).all()
        np.testing.assert_allclose(shuffled[0][1], alone[0][0], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(shuffled[1][1], alone[1][0], rtol=1e-6, atol=1e-7)
    finally:
        torch.set_num_threads(previous_threads)


def test_future_missingness_cannot_change_past_non_numeric_dropout(fitted_engine, test_data):
    engine, _ = fitted_engine
    targets = test_data.iloc[:5].copy()
    targets["load_pct"] = targets.load_pct.astype(object)
    targets.iloc[1, targets.columns.get_loc("load_pct")] = "unknown"
    expected, _ = engine.transform(targets)
    future_corrupted = targets.copy()
    future_corrupted.iloc[-1, future_corrupted.columns.get_loc("load_pct")] = np.nan
    actual, _ = engine.transform(future_corrupted)
    assert_frame_equal(actual.iloc[:2], expected.iloc[:2])
