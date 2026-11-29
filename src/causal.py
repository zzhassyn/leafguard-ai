"""Shared causal history boundaries for tabular features and neural sequences."""
from __future__ import annotations

import numpy as np
import pandas as pd


def past_history_mask(
    df: pd.DataFrame, history_df: pd.DataFrame, aid_col: str, date_col: str,
) -> np.ndarray:
    """Keep history strictly before each asset's first target, in history order."""
    if df.empty:
        return np.zeros(len(history_df), dtype=bool)
    targets = pd.DataFrame({"asset": df[aid_col].to_numpy(), "date": pd.to_datetime(df[date_col]).to_numpy()})
    first_target = targets.groupby("asset", sort=False)["date"].min()
    cutoff = history_df[aid_col].map(first_target)
    return (pd.to_datetime(history_df[date_col]) < cutoff).to_numpy(dtype=bool)


def repair_cycle_ids(
    frame: pd.DataFrame, aid_col: str, date_col: str, dsr_col: str | None,
) -> pd.Series:
    """Return cycle IDs for rows already sorted by asset and date.

    A repair counter can increase across a gap even though a repair occurred.
    The current counter also proves a reset when its implied repair date falls
    after the previous observation. Missing counters never become fake zeros.
    """
    if not dsr_col or dsr_col not in frame:
        return pd.Series(0, index=frame.index, dtype=np.int32)
    work = pd.DataFrame({
        "asset": frame[aid_col].to_numpy(),
        "date": pd.to_datetime(frame[date_col]).dt.normalize().to_numpy(),
        "age": pd.to_numeric(frame[dsr_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan),
    })
    age = work["age"].where(np.isfinite(work["age"]) & work["age"].ge(0))
    # Missing observations cannot hide a drop or a repair across a longer gap.
    # Forward fill only the comparison state, never the actual sensor inputs.
    previous_age = age.groupby(work["asset"], sort=False).ffill().groupby(work["asset"], sort=False).shift()
    previous_date = work["date"].where(age.notna()).groupby(work["asset"], sort=False).ffill().groupby(work["asset"], sort=False).shift()
    first_date = work["date"].groupby(work["asset"], sort=False).transform("first")
    previous_date = previous_date.fillna(first_date)
    elapsed_days = (work["date"] - previous_date).dt.total_seconds() / 86400.
    reset = age.lt(previous_age) | age.lt(elapsed_days)
    cycles = reset.groupby(work["asset"], sort=False).cumsum().to_numpy(dtype=np.int32)
    return pd.Series(cycles, index=frame.index)
