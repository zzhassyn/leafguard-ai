"""Kaggle/GitHub SOTA Tabular Deep Learning & Foundation Models (100% local on RTX 3050).

Integrates:
1. `pytabkit` RealMLP-TD (dholzmueller/pytabkit — #1 Kaggle TabArena tabular neural net):
   - RealMLP_TD_Regressor on smooth proximity target (`realmlp_prox`) for AP risk ranking
   - RealMLP_TD_Classifier on fault rows (`realmlp_cond`) for 7-class macro-F1
2. Optional `TabPFN` (PriorLabs/TabPFN — Tabular Foundation Model) for small-N 7-class Stage 2
   when local cached weights are available without gated authentication.

Gracefully degrades if packages/weights are unavailable so jury CPU/offline runs never fail.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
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
        cols = core + rest[: max(0, max_cols - len(core))]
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
class RealMLPFoldBundle:
    cols: list[str]
    medians: np.ndarray
    fault_classes: list[str]
    risk_model: Any | None = None
    fault_model: Any | None = None
    tabpfn_fault_model: Any | None = None
    tabpfn_cols: list[str] | None = None
    tabpfn_medians: np.ndarray | None = None

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray | None:
        if self.risk_model is None or not self.cols:
            return None
        mat, _ = _prepare_numeric_matrix(X, self.cols, self.medians)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = np.asarray(self.risk_model.predict(mat), dtype=np.float64)
        if not np.all(np.isfinite(pred)):
            return None
        return np.clip(pred, 1e-5, 1.0 - 1e-5)

    def predict_fault_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        n_c = len(self.fault_classes)
        if self.fault_model is not None and self.cols:
            mat, _ = _prepare_numeric_matrix(X, self.cols, self.medians)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = _align_cls_proba(self.fault_model, self.fault_model.predict_proba(mat), n_c)
            if np.all(np.isfinite(p)):
                out["realmlp_cond"] = p
        if self.tabpfn_fault_model is not None and self.tabpfn_cols is not None:
            mat_p, _ = _prepare_numeric_matrix(X, self.tabpfn_cols, self.tabpfn_medians)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = _align_cls_proba(self.tabpfn_fault_model, self.tabpfn_fault_model.predict_proba(mat_p), n_c)
            if np.all(np.isfinite(p)):
                out["tabpfn_cond"] = p
        return out


def _align_cls_proba(model: Any, proba: np.ndarray, n_classes: int) -> np.ndarray:
    classes_ = getattr(model, "classes_", None)
    if classes_ is None or len(classes_) == n_classes:
        return np.asarray(proba, dtype=np.float64)
    out = np.zeros((len(proba), n_classes), dtype=np.float64)
    for i, c in enumerate(classes_):
        out[:, int(c)] = proba[:, i]
    return out


def fit_sota_tabular_fold(
    train_df: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train_str: np.ndarray,
    schema: ResolvedSchema,
    cfg: dict[str, Any],
    seed: int = 42,
) -> RealMLPFoldBundle | None:
    m_cfg = cfg.get("models", {})
    use_realmlp = bool(m_cfg.get("use_realmlp", False)) and REALMLP_AVAILABLE
    use_tabpfn = bool(m_cfg.get("use_tabpfn", False))

    if not use_realmlp and not use_tabpfn:
        return None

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

    fault_classes = schema.fault_classes
    fault_to_idx = {c: i for i, c in enumerate(fault_classes)}
    y_prox, _ = build_smooth_proximity_target(train_df, y_train_str, schema, sharp=True)

    tr_fmask = y_train_str != schema.healthy_label
    X_tr_f = X_tr_mat[tr_fmask]
    y_tr_f = np.array([fault_to_idx[c] for c in y_train_str[tr_fmask]], dtype=np.int64)

    bundle = RealMLPFoldBundle(cols=cols, medians=medians, fault_classes=fault_classes)

    if use_realmlp and float(y_prox.max()) > 0.0:
        n_epochs = int(m_cfg.get("realmlp_epochs", 24))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                reg = RealMLP_TD_Regressor(
                    device=device,
                    n_epochs=n_epochs,
                    batch_size=512,
                    random_state=seed,
                    verbosity=0,
                    val_metric_name="rmse",
                )
                reg.fit(X_tr_mat, np.ascontiguousarray(y_prox, dtype=np.float32))
                bundle.risk_model = reg
            except Exception as exc:
                LOGGER.warning("RealMLP_TD_Regressor skipped: %s", exc)

            if len(X_tr_f) >= len(fault_classes) * 3 and len(np.unique(y_tr_f)) >= 2:
                try:
                    clf = RealMLP_TD_Classifier(
                        device=device,
                        n_epochs=min(36, n_epochs + 12),
                        batch_size=64,
                        random_state=seed,
                        verbosity=0,
                    )
                    clf.fit(np.ascontiguousarray(X_tr_f), np.ascontiguousarray(y_tr_f))
                    bundle.fault_model = clf
                except Exception as exc:
                    LOGGER.warning("RealMLP_TD_Classifier skipped: %s", exc)

    if use_tabpfn and len(X_tr_f) >= len(fault_classes) * 2 and len(np.unique(y_tr_f)) >= 2:
        try:
            cache_root = Path(".cache")
            os.environ.setdefault("SKRUB_DATA_DIRECTORY", str((cache_root / "skrub").resolve()))
            os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str((cache_root / "tabpfn").resolve()))
            from tabpfn import TabPFNClassifier

            # TabPFN excels with compact clean features (<= 80) and <= 5000 rows
            pfn_cols = select_sota_columns(X_train, max_cols=80)
            X_pfn_all, pfn_med = _prepare_numeric_matrix(X_train, pfn_cols)
            clf_pfn = TabPFNClassifier(device=device)
            clf_pfn.fit(X_pfn_all[tr_fmask], y_tr_f)
            bundle.tabpfn_fault_model = clf_pfn
            bundle.tabpfn_cols = pfn_cols
            bundle.tabpfn_medians = pfn_med
        except Exception as exc:
            LOGGER.warning("TabPFNClassifier skipped (likely gated/offline): %s", exc)

    return bundle
