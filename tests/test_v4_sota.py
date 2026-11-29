from __future__ import annotations

import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import models_sota as sota
from src.schema import ResolvedSchema


class SeedRegressor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        self.fit_X = X.copy()
        self.fit_y = y.copy()
        return self

    def predict(self, X):
        assert np.isfinite(X).all()
        return np.full(len(X), self.kwargs["random_state"] / 100.0)


class SeedClassifier(SeedRegressor):
    def fit(self, X, y):
        super().fit(X, y)
        self.classes_ = np.array([2, 0] if self.kwargs["random_state"] == 10 else [0, 2])
        return self

    def predict_proba(self, X):
        assert np.isfinite(X).all()
        p = [0.8, 0.2] if self.kwargs["random_state"] == 10 else [0.6, 0.4]
        return np.tile(p, (len(X), 1))


class LocalTabICL:
    """Cheap boundary double; refuses a constructor that could download weights."""

    def __init__(self, *, model_path, allow_auto_download, device, **kwargs):
        assert allow_auto_download is False
        assert device == "cuda"
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.kwargs = kwargs

    def fit(self, X, y):
        self.fit_X = X.copy()
        self.fit_y = y.copy()
        self.classes_ = np.array([1, 0] if set(y) == {0, 1} else [2, 0])
        return self

    def predict_proba(self, X):
        assert np.isfinite(X).all()
        p = [0.75, 0.25] if set(self.classes_) == {0, 1} else [0.3, 0.7]
        return np.tile(p, (len(X), 1))


@pytest.fixture
def fold_data():
    n = 30
    train = pd.DataFrame({
        "asset_id": ["a"] * n,
        "date": pd.date_range("2025-01-01", periods=n),
        "days_since_repair": np.arange(n),
    })
    X = pd.DataFrame({"z__vib": np.arange(n, dtype=float), "phys__constant": np.ones(n)})
    y = np.array(["healthy", "bearing", "seal"] * 10, dtype=object)
    schema = ResolvedSchema(
        mapping={"asset_id": "asset_id", "date": "date", "days_since_repair": "days_since_repair"},
        fault_classes=["bearing", "coupling", "seal"],
    )
    return train, X, y, schema


def enable_realmlp(monkeypatch):
    monkeypatch.setattr(sota, "REALMLP_AVAILABLE", True)
    monkeypatch.setattr(sota, "RealMLP_TD_Regressor", SeedRegressor, raising=False)
    monkeypatch.setattr(sota, "RealMLP_TD_Classifier", SeedClassifier, raising=False)


def test_seed_predictions_are_averaged_after_global_fault_alignment(monkeypatch, fold_data):
    enable_realmlp(monkeypatch)
    monkeypatch.setattr(sota, "_HAS_CUDA", False)
    train, X, y, schema = fold_data
    bundle = sota.fit_sota_tabular_fold(
        train, X, y, schema,
        {"models": {"use_realmlp": True, "realmlp_seeds": [10, 30], "realmlp_epochs": 64}},
    )
    target = X.iloc[:2].copy()
    target.loc[0, "z__vib"] = np.inf
    np.testing.assert_allclose(bundle.predict_risk(target), [0.2, 0.2])
    risks = bundle.predict_risk_by_family(target)
    assert set(risks) == {"realmlp_prox"}
    np.testing.assert_allclose(risks["realmlp_prox"], [0.2, 0.2])
    np.testing.assert_allclose(bundle.predict_fault_by_family(target)["realmlp_cond"], [[0.4, 0, 0.6]] * 2)
    assert len(bundle.risk_models) == len(bundle.fault_models) == 2
    assert bundle.risk_model is bundle.risk_models[0]
    for reg, clf in zip(bundle.risk_models, bundle.fault_models):
        assert reg.kwargs["device"] == clf.kwargs["device"] == "cpu"
        assert reg.kwargs["n_epochs"] == clf.kwargs["n_epochs"] == 64
        assert len(reg.fit_y) == len(train)
        assert len(clf.fit_y) == 20
        assert set(clf.fit_y) == {0, 2}
        # The regressor still learns the continuous proximity target, not binary risk.
        assert ((reg.fit_y > 0) & (reg.fit_y < 1)).any()


def test_full_class_permutation_is_aligned_too():
    model = SimpleNamespace(classes_=np.array([2, 0, 1]))
    np.testing.assert_allclose(
        sota._align_cls_proba(model, np.array([[0.2, 0.5, 0.3]]), 3),
        [[0.5, 0.3, 0.2]],
    )


def test_missing_optional_packages_skip_with_reasons(monkeypatch, fold_data, tmp_path, caplog):
    monkeypatch.setattr(sota, "REALMLP_AVAILABLE", False)
    monkeypatch.setattr(sota, "_HAS_CUDA", True)
    monkeypatch.setitem(sys.modules, "tabicl", None)
    checkpoint = tmp_path / "tabicl.ckpt"
    checkpoint.write_bytes(b"local checkpoint")
    train, X, y, schema = fold_data
    bundle = sota.fit_sota_tabular_fold(
        train, X, y, schema,
        {"models": {"use_realmlp": True, "use_tabicl": True, "tabicl_model_path": str(checkpoint)}},
    )
    assert bundle is None
    assert "RealMLP" in caplog.text
    assert "TabICL" in caplog.text


@pytest.mark.parametrize("case", ["no_path", "missing", "directory", "no_cuda"])
def test_tabicl_checks_gpu_and_local_checkpoint_before_initializing(monkeypatch, fold_data, tmp_path, caplog, case):
    def forbidden_init(**kwargs):
        pytest.fail("TabICL must not initialize without a local file and CUDA")

    monkeypatch.setitem(sys.modules, "tabicl", SimpleNamespace(TabICLClassifier=forbidden_init))
    monkeypatch.setattr(sota, "_HAS_CUDA", case != "no_cuda")
    checkpoint = tmp_path / "tabicl.ckpt"
    if case == "directory":
        checkpoint.mkdir()
    elif case == "no_cuda":
        checkpoint.write_bytes(b"local checkpoint")
    config = {"use_tabicl": True}
    if case != "no_path":
        config["tabicl_model_path"] = str(checkpoint)
    train, X, y, schema = fold_data
    assert sota.fit_sota_tabular_fold(train, X, y, schema, {"models": config}) is None
    assert "TabICL" in caplog.text
    assert ("CUDA" if case == "no_cuda" else "checkpoint") in caplog.text


def test_tabicl_produces_binary_risk_and_globally_aligned_conditional_faults(monkeypatch, fold_data, tmp_path):
    monkeypatch.setitem(sys.modules, "tabicl", SimpleNamespace(TabICLClassifier=LocalTabICL))
    monkeypatch.setattr(sota, "_HAS_CUDA", True)
    checkpoint = tmp_path / "tabicl.ckpt"
    checkpoint.write_bytes(b"local checkpoint")
    train, X, y, schema = fold_data
    bundle = sota.fit_sota_tabular_fold(train, X, y, schema, {"models": {
        "use_tabicl": True, "tabicl_model_path": str(checkpoint), "tabicl_n_estimators": 4,
        "tabicl_batch_size": 2,
    }}, seed=17)
    assert bundle is not None
    assert bundle.predict_risk(X.iloc[:2]) is None  # Legacy API remains the RealMLP head.
    assert set(bundle.predict_risk_by_family(X)) == {"tabicl_risk"}
    np.testing.assert_allclose(bundle.predict_risk_by_family(X.iloc[:2])["tabicl_risk"], [0.75, 0.75])
    np.testing.assert_allclose(bundle.predict_fault_by_family(X.iloc[:2])["tabicl_cond"], [[0.7, 0, 0.3]] * 2)


def test_tabicl_does_not_disappear_when_realmlp_is_also_enabled(monkeypatch, fold_data, tmp_path):
    enable_realmlp(monkeypatch)
    monkeypatch.setitem(sys.modules, "tabicl", SimpleNamespace(TabICLClassifier=LocalTabICL))
    monkeypatch.setattr(sota, "_HAS_CUDA", True)
    checkpoint = tmp_path / "tabicl.ckpt"
    checkpoint.write_bytes(b"local checkpoint")
    train, X, y, schema = fold_data
    bundle = sota.fit_sota_tabular_fold(train, X, y, schema, {"models": {
        "use_realmlp": True, "realmlp_seeds": [10, 30],
        "use_tabicl": True, "tabicl_model_path": str(checkpoint),
    }})
    assert set(bundle.predict_risk_by_family(X)) == {"realmlp_prox", "tabicl_risk"}
    assert set(bundle.predict_fault_by_family(X)) == {"realmlp_cond", "tabicl_cond"}
    # An optional GPU head must not make the bundle unloadable on the jury CPU.
    dumped = pickle.dumps(bundle)
    monkeypatch.setattr(sota, "_HAS_CUDA", False)
    monkeypatch.setitem(sys.modules, "tabicl", None)
    restored = pickle.loads(dumped)
    assert set(restored.predict_risk_by_family(X)) == {"realmlp_prox"}
    assert set(restored.predict_fault_by_family(X)) == {"realmlp_cond"}


def test_legacy_pickled_bundle_without_new_attributes_remains_predictable(fold_data):
    _, X, _, _ = fold_data
    legacy = object.__new__(sota.RealMLPFoldBundle)
    legacy.__dict__.update({
        "cols": ["z__vib"], "medians": np.array([14.5]),
        "fault_classes": ["bearing", "coupling", "seal"],
        "risk_model": SeedRegressor(random_state=30),
        "fault_model": SeedClassifier(random_state=30).fit(np.zeros((2, 1)), np.array([0, 2])),
        "tabpfn_fault_model": None, "tabpfn_cols": None, "tabpfn_medians": None,
    })
    restored = pickle.loads(pickle.dumps(legacy))
    np.testing.assert_allclose(restored.predict_risk(X), 0.3)
    np.testing.assert_allclose(restored.predict_risk_by_family(X)["realmlp_prox"], 0.3)
    np.testing.assert_allclose(restored.predict_fault_by_family(X)["realmlp_cond"], [[0.6, 0, 0.4]] * len(X))


def test_integer_seed_count_is_reproducible_and_uses_all_configured_seeds(monkeypatch, fold_data):
    enable_realmlp(monkeypatch)
    train, X, y, schema = fold_data
    cfg = {"models": {"use_realmlp": True, "realmlp_seeds": 5, "realmlp_epochs": 64}}
    first = sota.fit_sota_tabular_fold(train, X, y, schema, cfg, seed=10)
    second = sota.fit_sota_tabular_fold(train, X, y, schema, cfg, seed=10)
    assert len(first.risk_models) == len(first.fault_models) == 5
    assert [m.kwargs["random_state"] for m in first.risk_models] == [10, 11, 12, 13, 14]
    np.testing.assert_array_equal(first.predict_risk(X), second.predict_risk(X))


def test_legacy_tabpfn_setting_cannot_trigger_implicit_download(monkeypatch, fold_data, caplog):
    monkeypatch.setitem(sys.modules, "tabpfn", SimpleNamespace(
        TabPFNClassifier=lambda **kwargs: pytest.fail("Legacy TabPFN must not download a checkpoint"),
    ))
    train, X, y, schema = fold_data
    assert sota.fit_sota_tabular_fold(train, X, y, schema, {"models": {"use_tabpfn": True}}) is None
    assert "TabPFN" in caplog.text
