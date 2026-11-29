"""Behavioral checks for causal sequence families and fold-local auxiliary labels."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from src import models_nn as temporal
from src.schema import ResolvedSchema


def _schema() -> ResolvedSchema:
    return ResolvedSchema(
        mapping={"asset_id": "asset_id", "date": "date", "days_since_repair": "days_since_repair"},
        healthy_label="healthy", fault_classes=["wear", "imbalance"],
    )


def _training_rows(n: int = 24) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    frame = pd.DataFrame({
        "asset_id": ["a"] * n,
        "date": pd.date_range("2026-01-01", periods=n),
        "days_since_repair": list(range(30, 40)) + list(range(max(0, n - 10))),
    })
    labels = np.full(n, "healthy", dtype=object)
    labels[3:10] = "wear"
    features = pd.DataFrame({"z__vibration": np.linspace(-1, 1, n), "res__temperature": np.sin(np.arange(n))})
    return frame, features, labels


@pytest.fixture
def torch_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield torch
    torch.set_num_threads(previous)


@pytest.mark.parametrize("architecture", ["tcn_gru_attention", "transformer", "multiscale_resnet"])
def test_architecture_outputs_and_prefixes_are_causal(architecture, torch_cpu):
    torch = torch_cpu
    assert hasattr(temporal, "create_temporal_model"), "V4 temporal architecture factory is missing"
    model = temporal.create_temporal_model(architecture, in_dim=5, n_fault_classes=2, hidden_dim=16, dropout=0.0).eval()
    x = torch.randn(2, 42, 5)
    x[:, :, -1] = 1
    with torch.no_grad():
        risk, fault, auxiliary = model(x, return_aux=True)
        expected = model.encode_steps(x[:, :17])
        corrupted = x.clone()
        corrupted[:, 17:, :-1] = 500
        actual = model.encode_steps(corrupted)[:, :17]
    assert risk.shape == (2,)
    assert fault.shape == (2, 2)
    assert set(auxiliary) == {"fault_3d", "fault_7d", "fault_14d", "log_days_to_fault"}
    assert all(value.shape == (2,) and torch.isfinite(value).all() for value in auxiliary.values())
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_transformer_limits_each_attention_layer_to_35_days(torch_cpu):
    assert hasattr(temporal, "causal_attention_mask"), "35-day attention mask is missing"
    mask = temporal.causal_attention_mask(40, window=35)
    assert mask.shape == (40, 40)
    assert bool(mask[39, 4])  # 35 days ago is outside the 35 included positions.
    assert not bool(mask[39, 5])
    assert not bool(mask[9, 9])
    assert bool(mask[9, 10])


def test_fold_targets_use_calendar_days_and_censor_unfinished_fault_episodes():
    assert hasattr(temporal, "build_fold_auxiliary_targets"), "Censored fold-local targets are missing"
    frame, _, labels = _training_rows()
    targets, masks = temporal.build_fold_auxiliary_targets(frame, labels, _schema())
    # The observed repair on Jan 11 confirms the Jan 10 failure, not the final train date.
    assert targets["fault_3d"][7] == 1 and masks["fault_3d"][7]
    assert targets["fault_3d"][6] == 0 and masks["fault_3d"][6]
    assert targets["fault_14d"][0] == 1 and masks["fault_14d"][0]
    assert targets["log_days_to_fault"][7] == pytest.approx(np.log1p(2))
    assert masks["log_days_to_fault"][7]
    assert not masks["log_days_to_fault"][15]
    assert not masks["fault_14d"][-1]
    assert masks["fault_7d"].all()
    np.testing.assert_array_equal(targets["fault_7d"], labels != "healthy")

    # Cut inside the positive episode. Its end and exact remaining time are unknown.
    censored, censored_masks = temporal.build_fold_auxiliary_targets(frame.iloc[:8], labels[:8], _schema())
    assert not censored_masks["log_days_to_fault"].any()
    assert not censored_masks["fault_3d"][3:].any()
    # Positive 7d labels prove positive 14d inclusion without an exact event date.
    assert censored_masks["fault_14d"][3:].all()
    np.testing.assert_array_equal(censored["fault_14d"][3:], 1)
    assert censored_masks["fault_7d"].all()
    assert np.isfinite(np.concatenate(list(censored.values()))).all()


def test_fold_targets_do_not_treat_gaps_or_preventive_repairs_as_failures():
    assert hasattr(temporal, "build_fold_auxiliary_targets"), "Censored fold-local targets are missing"
    frame = pd.DataFrame({
        "asset_id": ["a", "a", "a", "a", "b", "b"],
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-10", "2026-01-11", "2026-01-01", "2026-01-02"]),
        "days_since_repair": [8, 9, 0, 1, 90, 0],
    })
    labels = np.array(["wear", "wear", "healthy", "healthy", "healthy", "healthy"])
    _, masks = temporal.build_fold_auxiliary_targets(frame, labels, _schema())
    assert not masks["log_days_to_fault"].any()


def test_auxiliary_target_order_is_independent_of_row_order():
    assert hasattr(temporal, "build_fold_auxiliary_targets"), "Censored fold-local targets are missing"
    frame, _, labels = _training_rows()
    expected, expected_masks = temporal.build_fold_auxiliary_targets(frame, labels, _schema())
    order = np.random.default_rng(2).permutation(len(frame))
    actual, actual_masks = temporal.build_fold_auxiliary_targets(frame.iloc[order], labels[order], _schema())
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name][order])
        np.testing.assert_array_equal(actual_masks[name], expected_masks[name][order])


def test_cold_start_augmentation_preserves_endpoint_and_real_suffix(torch_cpu):
    torch = torch_cpu
    assert hasattr(temporal, "augment_cold_start"), "25% cold-start augmentation is missing"
    x = torch.arange(2000 * 12 * 4, dtype=torch.float32).reshape(2000, 12, 4) + 1
    x[:, :, -1] = 1
    original = x.clone()
    augmented = temporal.augment_cold_start(x, np.random.default_rng(11))
    torch.testing.assert_close(x, original)  # Dataset tensors must remain reusable.
    torch.testing.assert_close(augmented[:, -1], original[:, -1])
    changed = (augmented != original).any(dim=2).any(dim=1)
    assert 0.22 < changed.float().mean().item() < 0.28
    for row in augmented[changed][:30]:
        valid = row[:, -1].bool()
        assert valid[-1] and ((~valid).to(torch.int8).diff() <= 0).all()


def test_seed_bag_trains_on_cpu_and_roundtrips_with_family_predictions(torch_cpu):
    assert hasattr(temporal, "TemporalNNEnsemble"), "Architecture/seed bag is missing"
    frame, features, labels = _training_rows()
    config = {"models": {
        "use_temporal_nn": True, "nn_architectures": ["tcn_gru_attention", "transformer", "multiscale_resnet"],
        "nn_seeds": [4, 9], "nn_epochs": 2, "nn_seq_len": 12, "nn_hidden_dim": 16,
        "nn_batch_size": 12, "nn_swa": True, "nn_amp": True,
    }}
    fitted = temporal.fit_temporal_nn_fold(frame, features, labels, None, None, None, _schema(), config)
    assert len(fitted.members) == 6
    restored = pickle.loads(pickle.dumps(fitted))
    risk, fault = restored.predict(frame, features, _schema(), batch_size=7)
    families = restored.predict_by_family(frame, features, _schema(), batch_size=7)
    assert set(families) == {"tcn_gru_attention", "transformer", "multiscale_resnet"}
    assert risk.shape == (24,) and fault.shape == (24, 2)
    assert np.isfinite(risk).all() and np.isfinite(fault).all()
    np.testing.assert_allclose(fault.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(risk, np.mean([r for r, _ in families.values()], axis=0), atol=1e-7)
    np.testing.assert_allclose(fault, np.mean([f for _, f in families.values()], axis=0), atol=1e-7)
    assert all(member.training_metadata["swa_used"] for member in fitted.members)
    empty_risk, empty_fault = fitted.predict(frame.iloc[:0], features.iloc[:0], _schema())
    assert empty_risk.shape == (0,) and empty_fault.shape == (0, 2)


def test_old_wrapper_state_dict_still_predicts(torch_cpu):
    torch = torch_cpu
    frame, features, _ = _training_rows()
    model = temporal.CausalTemporalDualNet(3, 2, hidden_dim=16).eval()
    wrapper = temporal.TemporalNNWrapper(list(features), 12, np.zeros(2), np.ones(2), ["wear", "imbalance"], model.state_dict(), 3, 16)
    # Old pickle objects have none of the V4 attributes in their instance state.
    for key in ("architecture", "dropout", "training_metadata"):
        wrapper.__dict__.pop(key, None)
    seq, _, _ = temporal.build_causal_sequences(frame, features, list(features), _schema(), seq_len=12, scaler_mean=np.zeros(2), scaler_std=np.ones(2))
    with torch.no_grad():
        expected_risk, expected_fault = model(torch.from_numpy(seq))
    risk, fault = wrapper.predict(frame, features, _schema())
    np.testing.assert_allclose(risk, torch.sigmoid(expected_risk).numpy(), atol=1e-7)
    np.testing.assert_allclose(fault, torch.softmax(expected_fault, -1).numpy(), atol=1e-7)


def test_outer_validation_labels_cannot_select_weights_or_swa(torch_cpu):
    torch = torch_cpu
    frame, features, labels = _training_rows()
    validation = frame.iloc[-6:].copy()
    validation["date"] += pd.Timedelta(days=30)
    validation_features = features.iloc[-6:]
    config = {"models": {
        "nn_architectures": ["tcn_gru_attention"], "nn_seeds": [7],
        "nn_epochs": 3, "nn_seq_len": 8, "nn_hidden_dim": 8,
        "nn_batch_size": 12, "nn_swa": True,
    }}
    first = temporal.fit_temporal_nn_fold(
        frame, features, labels, validation, validation_features,
        np.full(6, "healthy", dtype=object), _schema(), config,
    )
    changed = temporal.fit_temporal_nn_fold(
        frame, features, labels, validation, validation_features,
        np.array(["wear", "healthy", "wear", "healthy", "healthy", "wear"]), _schema(), config,
    )
    assert first.members[0].training_metadata == changed.members[0].training_metadata
    assert first.members[0].training_metadata["swa_used"]
    for name, weights in first.members[0].state_dict.items():
        torch.testing.assert_close(weights, changed.members[0].state_dict[name], rtol=0, atol=0)
    for expected, actual in zip(
        first.predict(validation, validation_features, _schema()),
        changed.predict(validation, validation_features, _schema()),
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("seeds", [[], [True], [1.5], "42"])
def test_invalid_nn_seed_lists_are_rejected(seeds, torch_cpu):
    frame, features, labels = _training_rows()
    with pytest.raises(ValueError, match="seed"):
        temporal.fit_temporal_nn_fold(frame, features, labels, None, None, None, _schema(), {"models": {"nn_seeds": seeds}})
