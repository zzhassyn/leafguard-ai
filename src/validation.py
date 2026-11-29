"""Dual-Axis Expanding Temporal + Group Unseen Cross-Validation (with 7-day embargo)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from src.schema import ResolvedSchema


@dataclass
class TemporalFold:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    val_is_unseen: np.ndarray
    train_end_date: pd.Timestamp
    val_start_date: pd.Timestamp
    val_end_date: pd.Timestamp


def make_temporal_unseen_folds(
    df: pd.DataFrame,
    schema: ResolvedSchema,
    n_folds: int = 4,
    embargo_days: int = 7,
    unseen_fraction: float = 0.20,
    seed: int = 42,
) -> list[TemporalFold]:
    """Build expanding temporal folds with an embargo gap AND held-out unseen assets.

    Each validation fold mirrors the hidden test structure:
    - strictly future dates (> train_end + embargo_days)
    - ~80% assets seen during training + ~20% completely unseen assets
    """
    if n_folds < 1:
        raise ValueError("n_folds must be positive")
    if embargo_days < 0:
        raise ValueError("embargo_days must be nonnegative")
    if not 0.0 <= unseen_fraction <= 1.0:
        raise ValueError("unseen_fraction must be between 0 and 1")
    date_col = schema.col("date")
    aid_col = schema.col("asset_id")
    ws_col = schema.col("workshop")

    dates = pd.to_datetime(df[date_col])
    unique_dates = np.sort(dates.unique())
    n_dates = len(unique_dates)

    # Reserve the first 40% of time as minimum history, split the remaining 60% into n_folds windows
    min_train_idx = max(30, int(n_dates * 0.42))
    remaining = n_dates - min_train_idx
    val_span = max(14, remaining // n_folds)

    rng = np.random.default_rng(seed)
    atype_col = schema.col("asset_type")
    all_assets = np.sort(df[aid_col].unique())

    # Stratify unseen asset buckets by asset_type so EVERY fold holds out ~unseen_fraction
    # of EVERY equipment type (exact mirror of Workshop_5 in hidden test, which has 12 of each type!).
    asset_bucket: dict[str, int] = {}
    asset_permutations: list[np.ndarray] = []
    if atype_col and atype_col in df.columns:
        asset_types = df.groupby(aid_col)[atype_col].first()
        for _, grp in asset_types.groupby(asset_types, dropna=False):
            a_ids = np.array(sorted(grp.index.tolist()))
            perm = rng.permutation(a_ids)
            asset_permutations.append(perm)
            for idx_a, aid in enumerate(perm):
                asset_bucket[aid] = int(idx_a % n_folds)
    else:
        perm = rng.permutation(all_assets)
        asset_permutations.append(perm)
        asset_bucket = {aid: int(i % n_folds) for i, aid in enumerate(perm)}

    folds: list[TemporalFold] = []
    for k in range(n_folds):
        val_start_pos = min_train_idx + k * val_span
        val_end_pos = n_dates - 1 if k == n_folds - 1 else min(n_dates - 1, val_start_pos + val_span - 1)
        if val_start_pos >= n_dates - 5:
            break

        val_start_date = pd.Timestamp(unique_dates[val_start_pos])
        val_end_date = pd.Timestamp(unique_dates[val_end_pos])
        train_end_date = val_start_date - pd.Timedelta(days=embargo_days)

        # Pick ~unseen_fraction of each asset_type to hide completely from this fold's training set
        unseen_assets: set[str] = set()
        for perm in asset_permutations:
            target_n = max(1, int(round(len(perm) * unseen_fraction))) if unseen_fraction > 0 else 0
            if target_n == 0:
                continue
            cands = sorted(aid for aid in perm if asset_bucket.get(aid) == k)
            if len(cands) > target_n:
                cands = list(rng.choice(cands, size=target_n, replace=False))
            elif len(cands) < target_n:
                # Larger holdouts may overlap across folds; retain the seeded bucket
                # and fill from a stable rotation of the same asset permutation.
                selected = set(cands)
                rotated = np.roll(perm, -(k * target_n))
                additions = [aid for aid in rotated if aid not in selected]
                cands.extend(additions[:target_n - len(cands)])
            unseen_assets.update(cands)

        train_mask = (dates < train_end_date) & (~df[aid_col].isin(unseen_assets))
        val_mask = (dates >= val_start_date) & (dates <= val_end_date)

        train_idx = np.flatnonzero(train_mask.to_numpy())
        val_idx = np.flatnonzero(val_mask.to_numpy())
        if len(train_idx) == 0 or len(val_idx) == 0:
            continue

        training_assets = df.iloc[train_idx][aid_col].unique()
        val_is_unseen = (~df.iloc[val_idx][aid_col].isin(training_assets)).to_numpy()
        folds.append(
            TemporalFold(
                fold_id=k,
                train_idx=train_idx,
                val_idx=val_idx,
                val_is_unseen=val_is_unseen,
                train_end_date=dates.iloc[train_idx].max(),
                val_start_date=val_start_date,
                val_end_date=val_end_date,
            )
        )
    return folds


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    risk_pred: np.ndarray,
    fault_pred: np.ndarray,
    fault_classes: list[str],
    healthy_label: str = "healthy",
    macro_f1_mode: str = "fault_only",
    unseen_mask: np.ndarray | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=object)
    fault_pred = np.asarray(fault_pred, dtype=object)
    risk_pred = np.asarray(risk_pred, dtype=float)

    y_bin = (y_true != healthy_label).astype(int)
    ap_all = float(average_precision_score(y_bin, risk_pred)) if y_bin.sum() > 0 else 0.0

    fault_mask = y_bin == 1
    if fault_mask.sum() > 0:
        f1_fault_only = float(
            f1_score(
                y_true[fault_mask],
                fault_pred[fault_mask],
                labels=fault_classes,
                average="macro",
                zero_division=0,
            )
        )
    else:
        f1_fault_only = 0.0

    f1_all_rows = float(
        f1_score(
            y_true,
            fault_pred,
            labels=fault_classes,
            average="macro",
            zero_division=0,
        )
    )

    primary_f1 = f1_fault_only if macro_f1_mode == "fault_only" else f1_all_rows
    metrics: dict[str, float] = {
        "ap": ap_all,
        "macro_f1": primary_f1,
        "macro_f1_fault_only": f1_fault_only,
        "macro_f1_all_rows": f1_all_rows,
        "n_rows": float(len(y_true)),
        "n_faults": float(fault_mask.sum()),
    }

    if unseen_mask is not None:
        unseen_mask = np.asarray(unseen_mask, dtype=bool)
        known_mask = ~unseen_mask
        for tag, m in [("known", known_mask), ("unseen", unseen_mask)]:
            if m.sum() > 0 and y_bin[m].sum() > 0:
                metrics[f"ap_{tag}"] = float(average_precision_score(y_bin[m], risk_pred[m]))
                fm = m & fault_mask
                metrics[f"macro_f1_{tag}"] = float(
                    f1_score(
                        y_true[fm] if macro_f1_mode == "fault_only" else y_true[m],
                        fault_pred[fm] if macro_f1_mode == "fault_only" else fault_pred[m],
                        labels=fault_classes,
                        average="macro",
                        zero_division=0,
                    )
                )
    return metrics
