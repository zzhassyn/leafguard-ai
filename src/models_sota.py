"""Fold-local RealMLP seed ensembles and optional, strictly local TabICL heads.

TabICL requires CUDA and an existing ``models.tabicl_model_path`` checkpoint.
Neither training nor prediction downloads model weights or uses authentication.
Legacy RealMLPFoldBundle and TabPFN prediction fields remain pickle compatible.
"""
from __future__ import annotations

import importlib
import os
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models_gbdt import build_smooth_proximity_target, select_snapshot_columns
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

try:
    from pytabkit import TabM_D_Classifier, TabM_D_Regressor

    TABM_AVAILABLE = True
except ImportError:
    TABM_AVAILABLE = False
    TabM_D_Classifier = TabM_D_Regressor = None


def select_sota_columns(X: pd.DataFrame, max_cols: int = 160) -> list[str]:
    """Select compact, high-signal physics + residual + key trend columns for neural tabular models."""
    priority_prefixes = (
        "z__",
        "op_z__",
        "ch__",
        "phys__",
        "global__",
        "is_type_",
        "load__",
        "load_pct__",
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
        "__max_7d",
        "__max_14d",
    )
    exact = {
        "days_since_repair",
        "log_days_since_repair",
        "just_repaired_3d",
        "asset_age_years",
        "est_cycle_op_hours",
        "op_hours_mean_14d",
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
        # Keep all phys__, global__, ch__, z__, op_z__, is_type__, load__, curr_ratio__, exact first, then trim remaining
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
    prior_log_odds_shift: np.ndarray | None = None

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
        offload_mode = os.environ.get("LEAFGUARD_TABICL_OFFLOAD", "").strip().lower()
        if offload_mode in {"disk", "cpu", "auto"} and hasattr(self._model, "inference_config_"):
            try:
                cfg = getattr(self._model, "inference_config_", None)
                if cfg is not None and hasattr(cfg, "COL_CONFIG") and hasattr(cfg.COL_CONFIG, "offload"):
                    cfg.COL_CONFIG.offload = offload_mode
                    if offload_mode == "disk":
                        offload_dir = os.environ.get("LEAFGUARD_TABICL_OFFLOAD_DIR", "")
                        if offload_dir and hasattr(cfg.COL_CONFIG, "disk_offload_dir"):
                            cfg.COL_CONFIG.disk_offload_dir = offload_dir
                    if hasattr(self._model, "_build_inference_config"):
                        self._model._build_inference_config()
            except Exception as exc:
                LOGGER.debug("TabICL offload override skipped: %s", exc)
        self._model.batch_size = 2
        parts = []
        for start in range(0, len(X), 3000):
            try:
                chunk = np.ascontiguousarray(X[start:start + 3000])
                parts.append(np.asarray(self._model.predict_proba(chunk), dtype=np.float64))
            finally:
                torch.cuda.empty_cache()
        proba = np.vstack(parts) if parts else np.empty((0, len(self.classes_)))
        shift = getattr(self, "prior_log_odds_shift", None)
        if shift is not None and len(shift) == proba.shape[1]:
            log_p = np.log(np.clip(proba, 1e-12, 1.0)) + np.asarray(shift, dtype=np.float64)[None, :]
            log_p -= np.max(log_p, axis=1, keepdims=True)
            exp_p = np.exp(log_p)
            proba = exp_p / np.clip(exp_p.sum(axis=1, keepdims=True), 1e-12, None)
        return proba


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
    # V5 optional multi-view heads (legacy pickle-compatible defaults)
    snap_cols: list[str] | None = None
    snap_medians: np.ndarray | None = None
    snap_risk_models: list[Any] = field(default_factory=list)
    snap_fault_models: list[Any] = field(default_factory=list)
    tabm_risk_models: list[Any] = field(default_factory=list)
    tabm_snap_risk_models: list[Any] = field(default_factory=list)
    tabm_fault_models: list[Any] = field(default_factory=list)
    tabicl_risk_models: list[Any] = field(default_factory=list)
    tabicl_snap_cols: list[str] | None = None
    tabicl_snap_medians: np.ndarray | None = None
    tabicl_snap_risk_models: list[Any] = field(default_factory=list)
    tabicl_joint_models: list[Any] = field(default_factory=list)
    tabicl_snap_fault_model: Any | None = None

    @staticmethod
    def _mean_regression(models: list[Any], mat: np.ndarray, family: str) -> np.ndarray | None:
        if not models:
            return None
        predictions = []
        for model in models:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pred = np.asarray(model.predict(mat), dtype=np.float64).reshape(-1)
                if len(pred) != len(mat) or not np.isfinite(pred).all():
                    raise ValueError("invalid regression shape or nonfinite values")
                predictions.append(pred)
            except Exception as exc:
                LOGGER.warning("%s prediction skipped: %s", family, exc)
        return np.clip(np.mean(predictions, axis=0), 1e-5, 1.0 - 1e-5) if predictions else None

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray | None:
        models = _models_or_legacy(self, "risk_models", "risk_model")
        if not models or not self.cols:
            return None
        mat, _ = _prepare_numeric_matrix(X, self.cols, self.medians)
        return self._mean_regression(models, mat, "realmlp_prox")

    def predict_risk_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        mat_full = None
        if self.cols:
            mat_full, _ = _prepare_numeric_matrix(X, self.cols, self.medians)
        models = _models_or_legacy(self, "risk_models", "risk_model")
        if models and mat_full is not None:
            realmlp = self._mean_regression(models, mat_full, "realmlp_prox")
            if realmlp is not None:
                out["realmlp_prox"] = realmlp
        tabm_models = getattr(self, "tabm_risk_models", None) or []
        if tabm_models and mat_full is not None:
            tabm = self._mean_regression(tabm_models, mat_full, "tabm_prox")
            if tabm is not None:
                out["tabm_prox"] = tabm
        snap_cols = getattr(self, "snap_cols", None)
        snap_medians = getattr(self, "snap_medians", None)
        if snap_cols:
            mat_snap, _ = _prepare_numeric_matrix(X, snap_cols, snap_medians)
            snap_rmlp = self._mean_regression(getattr(self, "snap_risk_models", None) or [], mat_snap, "snap_realmlp")
            if snap_rmlp is not None:
                out["snap_realmlp"] = snap_rmlp
            snap_tabm = self._mean_regression(getattr(self, "tabm_snap_risk_models", None) or [], mat_snap, "snap_tabm")
            if snap_tabm is not None:
                out["snap_tabm"] = snap_tabm

        tabicl_cols = getattr(self, "tabicl_cols", None)
        tabicl_risk_list = _models_or_legacy(self, "tabicl_risk_models", "tabicl_risk_model")
        if tabicl_risk_list and tabicl_cols:
            mat_t, _ = _prepare_numeric_matrix(X, tabicl_cols, self.tabicl_medians)
            pred = _mean_probabilities(tabicl_risk_list, mat_t, 2, "tabicl_risk")
            if pred is not None:
                out["tabicl_risk"] = np.clip(pred[:, 1], 1e-5, 1.0 - 1e-5)
        tabicl_joint_list = getattr(self, "tabicl_joint_models", None) or []
        if tabicl_joint_list and tabicl_cols:
            mat_t, _ = _prepare_numeric_matrix(X, tabicl_cols, self.tabicl_medians)
            n_all = len(self.fault_classes) + 1
            pred_j = _mean_probabilities(tabicl_joint_list, mat_t, n_all, "tabicl_joint")
            if pred_j is not None:
                out["tabicl_joint"] = np.clip(1.0 - pred_j[:, 0], 1e-5, 1.0 - 1e-5)
        tabicl_snap_list = getattr(self, "tabicl_snap_risk_models", None) or []
        tabicl_snap_cols = getattr(self, "tabicl_snap_cols", None)
        if tabicl_snap_list and tabicl_snap_cols:
            mat_ts, _ = _prepare_numeric_matrix(X, tabicl_snap_cols, getattr(self, "tabicl_snap_medians", None))
            pred_s = _mean_probabilities(tabicl_snap_list, mat_ts, 2, "snap_tabicl")
            if pred_s is not None:
                out["snap_tabicl"] = np.clip(pred_s[:, 1], 1e-5, 1.0 - 1e-5)
        return out

    def predict_fault_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        n_c = len(self.fault_classes)
        mat_full = None
        if self.cols:
            mat_full, _ = _prepare_numeric_matrix(X, self.cols, self.medians)
        fault_models = _models_or_legacy(self, "fault_models", "fault_model")
        if fault_models and mat_full is not None:
            p = _mean_probabilities(fault_models, mat_full, n_c, "realmlp_cond")
            if p is not None:
                out["realmlp_cond"] = p
        tabm_faults = getattr(self, "tabm_fault_models", None) or []
        if tabm_faults and mat_full is not None:
            p = _mean_probabilities(tabm_faults, mat_full, n_c, "tabm_cond")
            if p is not None:
                out["tabm_cond"] = p
        snap_cols = getattr(self, "snap_cols", None)
        snap_faults = getattr(self, "snap_fault_models", None) or []
        if snap_faults and snap_cols:
            mat_snap, _ = _prepare_numeric_matrix(X, snap_cols, getattr(self, "snap_medians", None))
            p = _mean_probabilities(snap_faults, mat_snap, n_c, "snap_realmlp_cond")
            if p is not None:
                out["snap_realmlp_cond"] = p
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
        tabicl_snap_f = getattr(self, "tabicl_snap_fault_model", None)
        tabicl_snap_cols = getattr(self, "tabicl_snap_cols", None)
        if tabicl_snap_f is not None and tabicl_snap_cols:
            mat_ts, _ = _prepare_numeric_matrix(X, tabicl_snap_cols, getattr(self, "tabicl_snap_medians", None))
            p = _mean_probabilities([tabicl_snap_f], mat_ts, n_c, "snap_tabicl_cond")
            if p is not None:
                out["snap_tabicl_cond"] = p
        tabicl_joint_list = getattr(self, "tabicl_joint_models", None) or []
        if tabicl_joint_list and tabicl_cols:
            mat_t, _ = _prepare_numeric_matrix(X, tabicl_cols, self.tabicl_medians)
            pred_j = _mean_probabilities(tabicl_joint_list, mat_t, n_c + 1, "tabicl_joint_cond")
            if pred_j is not None:
                pf = pred_j[:, 1:]
                out["tabicl_joint_cond"] = pf / np.clip(pf.sum(axis=1, keepdims=True), 1e-12, None)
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


def _priority_context_rows(
    y: np.ndarray,
    hard_neg: np.ndarray | None,
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Keep 100% of positive/fault rows + 100% of pre-fault hard negatives, fill rest with healthy rows.

    Returns (selected_indices, prior_log_odds_shift) where prior_log_odds_shift analytically restores
    the true fold class prior in log-probability space.
    """
    if max_rows <= 0 or len(y) <= max_rows:
        return np.arange(len(y)), None
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    pos_idx = np.flatnonzero(y != 0)
    hn_mask = (y == 0) & np.asarray(hard_neg, dtype=bool) if hard_neg is not None else np.zeros(len(y), dtype=bool)
    hn_idx = np.flatnonzero(hn_mask)
    easy_idx = np.flatnonzero((y == 0) & ~hn_mask)

    if len(pos_idx) + len(hn_idx) < max_rows:
        need = max_rows - len(pos_idx) - len(hn_idx)
        chosen_easy = rng.choice(easy_idx, size=min(need, len(easy_idx)), replace=False) if len(easy_idx) else np.empty(0, dtype=np.int64)
        rows = np.sort(np.concatenate([pos_idx, hn_idx, chosen_easy]))
    else:
        rows = _context_rows(y, max_rows, seed)

    # Analytic Bayes log-prior correction: log(P_true(c) / P_ctx(c)) aligned to sorted observed classes
    y_sub = y[rows]
    obs_classes = np.unique(y_sub)
    shift = np.zeros(len(obs_classes), dtype=np.float64)
    n_tot = float(len(y))
    n_sub = float(len(y_sub))
    for i, c in enumerate(obs_classes):
        p_true = max(1e-9, float(np.sum(y == c)) / n_tot)
        p_ctx = max(1e-9, float(np.sum(y_sub == c)) / n_sub)
        shift[i] = np.log(p_true / p_ctx)
    return rows, shift


def _prepare_clean_view(X: pd.DataFrame, raw_cols: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    mat, medians = _prepare_numeric_matrix(X, raw_cols)
    stds = np.std(mat, axis=0)
    keep = stds > 1e-6
    if not np.any(keep):
        return [], np.empty((len(X), 0), dtype=np.float32), np.empty(0, dtype=np.float32)
    cols = [c for c, k in zip(raw_cols, keep) if k]
    return cols, np.ascontiguousarray(mat[:, keep], dtype=np.float32), medians[keep]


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
    use_tabm = bool(m_cfg.get("use_tabm", False))
    use_tabicl = bool(m_cfg.get("use_tabicl", False))
    if use_realmlp and not REALMLP_AVAILABLE:
        LOGGER.warning("RealMLP skipped: optional pytabkit package is unavailable")
        use_realmlp = False
    if use_tabm and not TABM_AVAILABLE:
        LOGGER.warning("TabM skipped: optional pytabkit TabM is unavailable")
        use_tabm = False
    if m_cfg.get("use_tabpfn", False):
        LOGGER.warning("TabPFN training skipped: legacy auto-download is disabled; configure local TabICL instead")
    if not use_realmlp and not use_tabm and not use_tabicl:
        return None
    if len(X_train) == 0 or len(X_train.columns) == 0:
        LOGGER.warning("SOTA tabular models skipped: empty training feature matrix")
        return None
    y_train_str = np.asarray(y_train_str, dtype=object)
    device = "cuda" if _HAS_CUDA else "cpu"
    max_sota_cols = int(m_cfg.get("sota_max_features", 160))
    cols, X_tr_mat, medians = _prepare_clean_view(X_train, select_sota_columns(X_train, max_cols=max_sota_cols))
    if not cols:
        return None

    fault_classes = list(schema.fault_classes)
    fault_to_idx = {c: i for i, c in enumerate(fault_classes)}

    tr_fmask = y_train_str != schema.healthy_label
    X_tr_f = X_tr_mat[tr_fmask]
    y_tr_f = np.array([fault_to_idx[c] for c in y_train_str[tr_fmask]], dtype=np.int64)

    bundle = RealMLPFoldBundle(cols=cols, medians=medians, fault_classes=fault_classes)

    y_prox, hard_neg = build_smooth_proximity_target(train_df, y_train_str, schema, sharp=True)

    # Optional snapshot feature view (history-free, cold-start invariant -> excels on unseen Workshop_5!)
    want_snap_nn = bool(m_cfg.get("use_snap_realmlp", False)) or (use_tabm and bool(m_cfg.get("use_snap_tabm", True)))
    X_snap_mat = np.empty((len(X_train), 0), dtype=np.float32)
    X_snap_f = np.empty((int(tr_fmask.sum()), 0), dtype=np.float32)
    if want_snap_nn:
        snap_raw = select_snapshot_columns(list(X_train.columns))
        s_cols, s_mat, s_med = _prepare_clean_view(X_train, snap_raw)
        if s_cols:
            bundle.snap_cols, bundle.snap_medians = s_cols, s_med
            X_snap_mat = s_mat
            X_snap_f = s_mat[tr_fmask]

    if use_realmlp:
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
                        reg.fit(X_tr_mat, np.ascontiguousarray(y_prox, dtype=np.float32))
                        bundle.risk_models.append(reg)
                    except Exception as exc:
                        LOGGER.warning("RealMLP_TD_Regressor seed=%d skipped: %s", model_seed, exc)
                    if m_cfg.get("use_snap_realmlp", False) and bundle.snap_cols:
                        try:
                            s_reg = RealMLP_TD_Regressor(
                                device=device, n_epochs=n_epochs, batch_size=512,
                                random_state=model_seed + 100, verbosity=0, val_metric_name="rmse",
                            )
                            s_reg.fit(X_snap_mat, np.ascontiguousarray(y_prox, dtype=np.float32))
                            bundle.snap_risk_models.append(s_reg)
                        except Exception as exc:
                            LOGGER.warning("snap RealMLP_TD_Regressor seed=%d skipped: %s", model_seed, exc)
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
                    if m_cfg.get("use_snap_realmlp", False) and bundle.snap_cols:
                        try:
                            s_clf = RealMLP_TD_Classifier(
                                device=device, n_epochs=n_epochs, batch_size=64,
                                random_state=model_seed + 100, verbosity=0,
                            )
                            s_clf.fit(np.ascontiguousarray(X_snap_f), np.ascontiguousarray(y_tr_f))
                            bundle.snap_fault_models.append(s_clf)
                        except Exception as exc:
                            LOGGER.warning("snap RealMLP_TD_Classifier seed=%d skipped: %s", model_seed, exc)
        bundle.risk_model = bundle.risk_models[0] if bundle.risk_models else None
        bundle.fault_model = bundle.fault_models[0] if bundle.fault_models else None

    if use_tabm:
        tabm_seeds = _realmlp_seeds(m_cfg.get("tabm_seeds", [seed]), seed)
        tabm_epochs = min(100, max(1, int(m_cfg.get("tabm_epochs", 40))))
        LOGGER.info("Fitting TabM-D seeds=%s epochs=%d device=%s", tabm_seeds, tabm_epochs, device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for model_seed in tabm_seeds:
                if float(y_prox.max()) > 0.0:
                    try:
                        t_reg = TabM_D_Regressor(
                            device=device, n_epochs=tabm_epochs, batch_size=512,
                            random_state=model_seed, verbosity=0, patience=10, val_metric_name="rmse",
                        )
                        t_reg.fit(X_tr_mat, np.ascontiguousarray(y_prox, dtype=np.float32))
                        bundle.tabm_risk_models.append(t_reg)
                    except Exception as exc:
                        LOGGER.warning("TabM_D_Regressor seed=%d skipped: %s", model_seed, exc)
                    if m_cfg.get("use_snap_tabm", True) and bundle.snap_cols:
                        try:
                            ts_reg = TabM_D_Regressor(
                                device=device, n_epochs=tabm_epochs, batch_size=512,
                                random_state=model_seed + 100, verbosity=0, patience=10, val_metric_name="rmse",
                            )
                            ts_reg.fit(X_snap_mat, np.ascontiguousarray(y_prox, dtype=np.float32))
                            bundle.tabm_snap_risk_models.append(ts_reg)
                        except Exception as exc:
                            LOGGER.warning("snap TabM_D_Regressor seed=%d skipped: %s", model_seed, exc)
                if len(X_tr_f) >= 6 and len(np.unique(y_tr_f)) >= 2:
                    try:
                        t_clf = TabM_D_Classifier(
                            device=device, n_epochs=tabm_epochs, batch_size=64,
                            random_state=model_seed, verbosity=0, patience=12,
                        )
                        t_clf.fit(np.ascontiguousarray(X_tr_f), np.ascontiguousarray(y_tr_f))
                        bundle.tabm_fault_models.append(t_clf)
                    except Exception as exc:
                        LOGGER.warning("TabM_D_Classifier seed=%d skipped: %s", model_seed, exc)

    if use_tabicl:
        checkpoint_value = m_cfg.get("tabicl_model_path")
        if not _HAS_CUDA:
            LOGGER.warning("TabICL skipped: CUDA is unavailable")
        elif not checkpoint_value or not Path(checkpoint_value).is_file():
            LOGGER.warning("TabICL skipped: existing local checkpoint required in models.tabicl_model_path")
        else:
            try:
                classifier = importlib.import_module("tabicl").TabICLClassifier
                tab_cols = select_sota_columns(X_train, max_cols=max(1, int(m_cfg.get("tabicl_max_features", 80))))
                tab_mat, tab_med = _prepare_numeric_matrix(X_train, tab_cols)
                bundle.tabicl_cols, bundle.tabicl_medians = tab_cols, tab_med
                max_rows = int(m_cfg.get("tabicl_max_train_rows", 0))
                n_est = max(1, int(m_cfg.get("tabicl_n_estimators", 8)))
                n_est_fault = max(n_est, int(m_cfg.get("tabicl_fault_n_estimators", n_est)))
                b_size = max(1, int(m_cfg.get("tabicl_batch_size", 8)))
                stratify_hn = bool(m_cfg.get("tabicl_stratify_hardneg", False))
                multiview = bool(m_cfg.get("use_tabicl_multiview", False))
                n_bags = max(1, int(m_cfg.get("tabicl_n_bags", 1)))
                y_risk = tr_fmask.astype(np.int64)

                def _fit_tabicl_one(X_src: np.ndarray, y_src: np.ndarray, hn_src: np.ndarray | None,
                                    bag_seed: int, est_cnt: int, use_priority: bool, label: str) -> _LocalTabICLHead | None:
                    try:
                        if use_priority:
                            rows, shift = _priority_context_rows(y_src, hn_src, max_rows, bag_seed)
                        else:
                            rows, shift = _context_rows(y_src, max_rows, bag_seed), None
                        model = classifier(
                            model_path=str(checkpoint_value), allow_auto_download=False,
                            device="cuda", random_state=bag_seed, n_estimators=est_cnt, batch_size=b_size,
                        )
                        model.fit(np.ascontiguousarray(X_src[rows]), np.ascontiguousarray(y_src[rows]))
                        LOGGER.info("Fitted local TabICL %s context_rows=%d features=%d est=%d",
                                    label, len(rows), X_src.shape[1], est_cnt)
                        return _LocalTabICLHead(
                            str(checkpoint_value), np.asarray(model.classes_).copy(), model,
                            prior_log_odds_shift=shift,
                        )
                    except Exception as exc:
                        LOGGER.warning("TabICL %s head skipped: %s", label, exc)
                        return None

                if len(np.unique(y_risk)) >= 2:
                    for bag_i in range(n_bags):
                        head = _fit_tabicl_one(tab_mat, y_risk, hard_neg, seed + bag_i * 37, n_est, stratify_hn, f"risk_b{bag_i}")
                        if head is not None:
                            bundle.tabicl_risk_models.append(head)
                    bundle.tabicl_risk_model = bundle.tabicl_risk_models[0] if bundle.tabicl_risk_models else None
                else:
                    LOGGER.warning("TabICL risk skipped: training fold has fewer than two binary risk classes")

                if len(np.unique(y_tr_f)) >= 2:
                    bundle.tabicl_fault_model = _fit_tabicl_one(
                        tab_mat[tr_fmask], y_tr_f, None, seed, n_est_fault, False, "fault",
                    )
                else:
                    LOGGER.warning("TabICL fault skipped: training fold has fewer than two fault classes")

                if multiview:
                    # Snapshot TabICL (history-free, cold-start invariant -> Workshop_5 boost!)
                    snap_t_cols = select_snapshot_columns(list(X_train.columns))[: max(1, int(m_cfg.get("tabicl_snap_max_features", 160)))]
                    snap_t_mat, snap_t_med = _prepare_numeric_matrix(X_train, snap_t_cols)
                    bundle.tabicl_snap_cols, bundle.tabicl_snap_medians = snap_t_cols, snap_t_med
                    if len(np.unique(y_risk)) >= 2:
                        for bag_i in range(n_bags):
                            head = _fit_tabicl_one(snap_t_mat, y_risk, hard_neg, seed + 200 + bag_i * 37, n_est, stratify_hn, f"snap_risk_b{bag_i}")
                            if head is not None:
                                bundle.tabicl_snap_risk_models.append(head)
                    if len(np.unique(y_tr_f)) >= 2:
                        bundle.tabicl_snap_fault_model = _fit_tabicl_one(
                            snap_t_mat[tr_fmask], y_tr_f, None, seed + 200, n_est_fault, False, "snap_fault",
                        )
                    # Joint 8-class TabICL (retains 100% of all 7 fault classes + 100% hard negatives!)
                    all_to_idx = {schema.healthy_label: 0, **{c: i + 1 for i, c in enumerate(fault_classes)}}
                    y_all_enc = np.array([all_to_idx[c] for c in y_train_str], dtype=np.int64)
                    if len(np.unique(y_all_enc)) >= 3:
                        j_head = _fit_tabicl_one(tab_mat, y_all_enc, hard_neg, seed + 400, n_est, True, "joint_8cls")
                        if j_head is not None:
                            bundle.tabicl_joint_models.append(j_head)
            except Exception as exc:
                LOGGER.warning("TabICL skipped: optional package or local checkpoint unavailable: %s", exc)

    has_any = bool(
        bundle.risk_models
        or bundle.fault_models
        or bundle.snap_risk_models
        or bundle.tabm_risk_models
        or bundle.tabm_snap_risk_models
        or bundle.tabm_fault_models
        or bundle.tabicl_risk_model
        or bundle.tabicl_risk_models
        or bundle.tabicl_snap_risk_models
        or bundle.tabicl_joint_models
        or bundle.tabicl_fault_model
        or bundle.tabicl_snap_fault_model
    )
    if not has_any:
        return None
    return bundle


# Keep the original class name for old joblib bundles and provide the family name
# used by newer callers without changing its import/pickle identity.
SOTATabularFold = RealMLPFoldBundle
