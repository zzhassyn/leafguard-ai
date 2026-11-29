"""Fold-local RealMLP seed ensembles and optional, strictly local TabICL heads.

TabICL requires CUDA and an existing ``models.tabicl_model_path`` checkpoint.
Neither training nor prediction downloads model weights or uses authentication.
Legacy RealMLPFoldBundle and TabPFN prediction fields remain pickle compatible.
"""
from __future__ import annotations

import importlib
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models_gbdt import build_smooth_proximity_target
from src.schema import ResolvedSchema
from src.utils import LOGGER

try:
    import torch

    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    _HAS_CUDA = False

try:
    from pytabkit import RealMLP_TD_Classifier, RealMLP_TD_Regressor

    REALMLP_AVAILABLE = True
except ImportError:
    REALMLP_AVAILABLE = False
    RealMLP_TD_Classifier = RealMLP_TD_Regressor = None


def select_sota_columns(X: pd.DataFrame, max_cols: int = 160) -> list[str]:
    """Select compact, high-signal physics + residual + key trend columns for neural tabular models."""
    priority_prefixes = (
        "z__",
        "phys__",
        "global__",
        "is_type_",
        "load__",
        "curr_ratio__",
    )
    priority_suffixes = (
        "__slope_7d",
        "__slope_14d",
        "__accel_7_14",
        "__ewm3_minus_14",
        "__z_eb",
        "__cusum",
        "__proj_7d",
        "__mean_7d",
        "__std_7d",
    )
    exact = {
        "days_since_repair",
        "log_days_since_repair",
        "just_repaired_3d",
        "asset_age_years",
        "est_cycle_op_hours",
        "raw__load_pct",
        "raw__ambient_temp_c",
        "raw__rpm",
        "raw__nominal_power_kw",
        "raw__nominal_current_a",
    }
    cols = [
        c
        for c in X.columns
        if c in exact
        or c.startswith(priority_prefixes)
        or c.endswith(priority_suffixes)
    ]
    if len(cols) > max_cols:
        # Keep all phys__, global__, z__, is_type__, load__, curr_ratio__, exact first, then trim remaining
        core = [
            c
            for c in cols
            if c in exact or c.startswith(priority_prefixes)
        ]
        rest = [c for c in cols if c not in core]
        cols = (core + rest)[:max_cols]
    return cols if cols else list(X.columns[:max_cols])


def _prepare_numeric_matrix(
    X: pd.DataFrame,
    cols: list[str],
    medians: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    mat = X[cols].to_numpy(dtype=np.float32, copy=True)
    if medians is None:
        with np.errstate(all="ignore"):
            medians = np.nanmedian(mat, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
    nan_mask = ~np.isfinite(mat)
    if nan_mask.any():
        col_idx = np.where(nan_mask)[1]
        mat[nan_mask] = medians[col_idx]
    return np.ascontiguousarray(mat, dtype=np.float32), medians


@dataclass
class _LocalTabICLHead:
    """Defer optional imports/checkpoint loading until GPU prediction is possible.

    Official TabICL pickles reload their checkpoint during unpickling. Keeping that
    pickle as bytes prevents an optional head from breaking CPU bundle loading or
    loading on a machine without the optional package. The checkpoint path remains
    relative when configured that way, so an exported workspace can retain it.
    """

    checkpoint_path: str
    classes_: np.ndarray
    _model: Any | None = None
    _serialized_model: bytes | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if self._model is not None:
            state["_serialized_model"] = pickle.dumps(self._model, protocol=pickle.HIGHEST_PROTOCOL)
        state["_model"] = None
        return state

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not _HAS_CUDA:
            raise RuntimeError("CUDA is unavailable; optional TabICL head skipped")
        if not Path(self.checkpoint_path).is_file():
            raise RuntimeError(f"local TabICL checkpoint is unavailable: {self.checkpoint_path}")
        importlib.import_module("tabicl")
        if self._model is None:
            if self._serialized_model is None:
                raise RuntimeError("TabICL fitted state is unavailable")
            self._model = pickle.loads(self._serialized_model)
        return self._model.predict_proba(X)


def _models_or_legacy(bundle: Any, list_name: str, legacy_name: str) -> list[Any]:
    models = getattr(bundle, list_name, None)
    if models:
        return models
    legacy = getattr(bundle, legacy_name, None)
    return [legacy] if legacy is not None else []


def _mean_probabilities(models: list[Any], mat: np.ndarray, n_classes: int, family: str) -> np.ndarray | None:
    predictions = []
    for model in models:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = _align_cls_proba(model, model.predict_proba(mat), n_classes)
            if pred.shape[0] != len(mat) or not np.isfinite(pred).all():
                raise ValueError("invalid probability shape or nonfinite values")
            predictions.append(pred)
        except Exception as exc:
            LOGGER.warning("%s prediction skipped: %s", family, exc)
    return np.mean(predictions, axis=0) if predictions else None


@dataclass
class RealMLPFoldBundle:
    cols: list[str]
    medians: np.ndarray
    fault_classes: list[str]
    risk_model: Any | None = None
    fault_model: Any | None = None
    tabpfn_fault_model: Any | None = None
    tabpfn_cols: list[str] | None = None
    tabpfn_medians: np.ndarray | None = None
    risk_models: list[Any] = field(default_factory=list)
    fault_models: list[Any] = field(default_factory=list)
    tabicl_risk_model: Any | None = None
    tabicl_fault_model: Any | None = None
    tabicl_cols: list[str] | None = None
    tabicl_medians: np.ndarray | None = None

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray | None:
        models = _models_or_legacy(self, "risk_models", "risk_model")
        if not models or not self.cols:
            return None
        mat, _ = _prepare_numeric_matrix(X, self.cols, self.medians)
        predictions = []
        for model in models:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pred = np.asarray(model.predict(mat), dtype=np.float64).reshape(-1)
                if len(pred) != len(X) or not np.isfinite(pred).all():
                    raise ValueError("invalid regression shape or nonfinite values")
                predictions.append(pred)
            except Exception as exc:
                LOGGER.warning("realmlp_prox prediction skipped: %s", exc)
        return np.clip(np.mean(predictions, axis=0), 1e-5, 1.0 - 1e-5) if predictions else None

    def predict_risk_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        realmlp = self.predict_risk(X)
        if realmlp is not None:
            out["realmlp_prox"] = realmlp
        tabicl = getattr(self, "tabicl_risk_model", None)
        tabicl_cols = getattr(self, "tabicl_cols", None)
        if tabicl is not None and tabicl_cols:
            mat, _ = _prepare_numeric_matrix(X, tabicl_cols, self.tabicl_medians)
            pred = _mean_probabilities([tabicl], mat, 2, "tabicl_risk")
            if pred is not None:
                out["tabicl_risk"] = np.clip(pred[:, 1], 1e-5, 1.0 - 1e-5)
        return out

    def predict_fault_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        n_c = len(self.fault_classes)
        fault_models = _models_or_legacy(self, "fault_models", "fault_model")
        if fault_models and self.cols:
            mat, _ = _prepare_numeric_matrix(X, self.cols, self.medians)
            p = _mean_probabilities(fault_models, mat, n_c, "realmlp_cond")
            if p is not None:
                out["realmlp_cond"] = p
        if getattr(self, "tabpfn_fault_model", None) is not None and self.tabpfn_cols is not None:
            mat_p, _ = _prepare_numeric_matrix(X, self.tabpfn_cols, self.tabpfn_medians)
            p = _mean_probabilities([self.tabpfn_fault_model], mat_p, n_c, "tabpfn_cond")
            if p is not None:
                out["tabpfn_cond"] = p
        tabicl = getattr(self, "tabicl_fault_model", None)
        tabicl_cols = getattr(self, "tabicl_cols", None)
        if tabicl is not None and tabicl_cols:
            mat, _ = _prepare_numeric_matrix(X, tabicl_cols, self.tabicl_medians)
            p = _mean_probabilities([tabicl], mat, n_c, "tabicl_cond")
            if p is not None:
                out["tabicl_cond"] = p
        return out


def _align_cls_proba(model: Any, proba: np.ndarray, n_classes: int) -> np.ndarray:
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2 or np.any(proba < 0):
        raise ValueError("classifier probabilities must be a nonnegative matrix")
    classes_ = getattr(model, "classes_", None)
    if classes_ is None:
        if proba.shape[1] != n_classes:
            raise ValueError("classifier without classes_ has an inconsistent output width")
        return proba
    if len(classes_) != proba.shape[1]:
        raise ValueError("classifier classes_ and probability width differ")
    out = np.zeros((len(proba), n_classes), dtype=np.float64)
    used = set()
    for i, c in enumerate(classes_):
        idx = int(c)
        if idx != c or idx < 0 or idx >= n_classes or idx in used:
            raise ValueError("classifier class is outside the global encoded class order")
        used.add(idx)
        out[:, idx] = proba[:, i]
    return out


def _realmlp_seeds(value: Any, seed: int) -> list[int]:
    """An integer is a bag count; an explicit list contains reproducible seeds."""
    if isinstance(value, (int, np.integer)):
        if value < 1:
            raise ValueError("realmlp_seeds count must be positive")
        return list(range(seed, seed + int(value)))
    seeds = list(dict.fromkeys(int(s) for s in value))
    if not seeds:
        raise ValueError("realmlp_seeds list must not be empty")
    return seeds


def _context_rows(y: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    """Deterministic train-only context sampling that retains every observed class."""
    if max_rows <= 0 or len(y) <= max_rows:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    if max_rows < len(classes):
        raise ValueError("tabicl_max_train_rows is smaller than the observed class count")
    required = np.array([rng.choice(np.flatnonzero(y == c)) for c in classes], dtype=np.int64)
    remaining = np.setdiff1d(np.arange(len(y)), required)
    extra = rng.choice(remaining, size=max_rows - len(required), replace=False)
    return np.sort(np.concatenate([required, extra]))


def fit_sota_tabular_fold(
    train_df: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train_str: np.ndarray,
    schema: ResolvedSchema,
    cfg: dict[str, Any],
    seed: int = 42,
) -> RealMLPFoldBundle | None:
    m_cfg = cfg.get("models", {})
    use_realmlp = bool(m_cfg.get("use_realmlp", False))
    use_tabicl = bool(m_cfg.get("use_tabicl", False))
    if use_realmlp and not REALMLP_AVAILABLE:
        LOGGER.warning("RealMLP skipped: optional pytabkit package is unavailable")
        use_realmlp = False
    if m_cfg.get("use_tabpfn", False):
        LOGGER.warning("TabPFN training skipped: legacy auto-download is disabled; configure local TabICL instead")
    if not use_realmlp and not use_tabicl:
        return None
    if len(X_train) == 0 or len(X_train.columns) == 0:
        LOGGER.warning("SOTA tabular models skipped: empty training feature matrix")
        return None
    y_train_str = np.asarray(y_train_str, dtype=object)
    device = "cuda" if _HAS_CUDA else "cpu"
    cols = select_sota_columns(X_train, max_cols=160)
    X_tr_mat, medians = _prepare_numeric_matrix(X_train, cols)
    # Drop zero-variance columns strictly using train_df std so RealMLP scaling never divides by zero
    stds = np.std(X_tr_mat, axis=0)
    keep = stds > 1e-6
    if not np.any(keep):
        return None
    cols = [c for c, k in zip(cols, keep) if k]
    X_tr_mat = np.ascontiguousarray(X_tr_mat[:, keep], dtype=np.float32)
    medians = medians[keep]

    fault_classes = list(schema.fault_classes)
    fault_to_idx = {c: i for i, c in enumerate(fault_classes)}

    tr_fmask = y_train_str != schema.healthy_label
    X_tr_f = X_tr_mat[tr_fmask]
    y_tr_f = np.array([fault_to_idx[c] for c in y_train_str[tr_fmask]], dtype=np.int64)

    bundle = RealMLPFoldBundle(cols=cols, medians=medians, fault_classes=fault_classes)

    if use_realmlp:
        y_prox, _ = build_smooth_proximity_target(train_df, y_train_str, schema, sharp=True)
        seeds = _realmlp_seeds(m_cfg.get("realmlp_seeds", [seed]), seed)
        n_epochs = min(64, max(1, int(m_cfg.get("realmlp_epochs", 24))))
        LOGGER.info("Fitting RealMLP seeds=%s epochs=%d device=%s", seeds, n_epochs, device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for model_seed in seeds:
                if float(y_prox.max()) > 0.0:
                    try:
                        reg = RealMLP_TD_Regressor(
                            device=device, n_epochs=n_epochs, batch_size=512,
                            random_state=model_seed, verbosity=0, val_metric_name="rmse",
                        )
                        # Internal validation is drawn only from this training fold.
                        reg.fit(X_tr_mat, np.ascontiguousarray(y_prox, dtype=np.float32))
                        bundle.risk_models.append(reg)
                    except Exception as exc:
                        LOGGER.warning("RealMLP_TD_Regressor seed=%d skipped: %s", model_seed, exc)
                if len(X_tr_f) >= 6 and len(np.unique(y_tr_f)) >= 2:
                    try:
                        clf = RealMLP_TD_Classifier(
                            device=device, n_epochs=n_epochs, batch_size=64,
                            random_state=model_seed, verbosity=0,
                        )
                        clf.fit(np.ascontiguousarray(X_tr_f), np.ascontiguousarray(y_tr_f))
                        bundle.fault_models.append(clf)
                    except Exception as exc:
                        LOGGER.warning("RealMLP_TD_Classifier seed=%d skipped: %s", model_seed, exc)
        bundle.risk_model = bundle.risk_models[0] if bundle.risk_models else None
        bundle.fault_model = bundle.fault_models[0] if bundle.fault_models else None

    if use_tabicl:
        checkpoint_value = m_cfg.get("tabicl_model_path")
        if not _HAS_CUDA:
            LOGGER.warning("TabICL skipped: CUDA is unavailable")
        elif not checkpoint_value or not Path(checkpoint_value).is_file():
            LOGGER.warning("TabICL skipped: existing local checkpoint required in models.tabicl_model_path")
        else:
            try:
                # Official API: https://github.com/soda-inria/tabicl
                # Existing model_path + allow_auto_download=False never contacts HF.
                classifier = importlib.import_module("tabicl").TabICLClassifier
                tab_cols = select_sota_columns(X_train, max_cols=max(1, int(m_cfg.get("tabicl_max_features", 80))))
                tab_mat, tab_med = _prepare_numeric_matrix(X_train, tab_cols)
                bundle.tabicl_cols, bundle.tabicl_medians = tab_cols, tab_med
                max_rows = int(m_cfg.get("tabicl_max_train_rows", 0))
                kwargs = dict(
                    model_path=str(checkpoint_value), allow_auto_download=False,
                    device="cuda", random_state=seed,
                    n_estimators=max(1, int(m_cfg.get("tabicl_n_estimators", 8))),
                    batch_size=max(1, int(m_cfg.get("tabicl_batch_size", 8))),
                )
                y_risk = tr_fmask.astype(np.int64)
                heads = []
                if len(np.unique(y_risk)) >= 2:
                    heads.append(("risk", tab_mat, y_risk))
                else:
                    LOGGER.warning("TabICL risk skipped: training fold has fewer than two binary risk classes")
                if len(np.unique(y_tr_f)) >= 2:
                    heads.append(("fault", tab_mat[tr_fmask], y_tr_f))
                else:
                    LOGGER.warning("TabICL fault skipped: training fold has fewer than two fault classes")
                for head_name, head_X, head_y in heads:
                    try:
                        rows = _context_rows(head_y, max_rows, seed)
                        model = classifier(**kwargs)
                        model.fit(np.ascontiguousarray(head_X[rows]), np.ascontiguousarray(head_y[rows]))
                        head = _LocalTabICLHead(str(checkpoint_value), np.asarray(model.classes_).copy(), model)
                        setattr(bundle, f"tabicl_{head_name}_model", head)
                        LOGGER.info("Fitted local TabICL %s context_rows=%d features=%d", head_name, len(rows), len(tab_cols))
                    except Exception as exc:
                        LOGGER.warning("TabICL %s head skipped: %s", head_name, exc)
            except Exception as exc:
                LOGGER.warning("TabICL skipped: optional package or local checkpoint unavailable: %s", exc)

    if not (bundle.risk_models or bundle.fault_models or bundle.tabicl_risk_model or bundle.tabicl_fault_model):
        return None
    return bundle


# Keep the original class name for old joblib bundles and provide the family name
# used by newer callers without changing its import/pickle identity.
SOTATabularFold = RealMLPFoldBundle
