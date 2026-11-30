"""Strictly causal, repair-aware, domain-specific feature engineering engine.

Anti-leakage guarantees:
1. Every rolling/expanding/EWM/slope/CUSUM statistic uses ONLY days <= t within (asset_id, repair_cycle_id).
2. Zero future lookups (no center=True, no negative shifts, no bfill, no test-wide aggregations).
3. Zero asset_id memorization (asset_id is used ONLY as a causal grouping key, never as a model feature).
4. Empirical Bayes shrinkage smoothly handles ~20% unseen cold-start assets in test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.causal import past_history_mask, repair_cycle_ids
from src.residuals import CounterfactualResidualModel
from src.schema import ResolvedSchema


def _causal_rolling_slope(arr: np.ndarray, window: int) -> np.ndarray:
    """Fast strictly-causal OLS slope over the last `window` finite observations ending at t."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float32)
    if n < 2:
        return out
    for t in range(1, n):
        start = max(0, t - window + 1)
        seg = arr[start : t + 1]
        valid = np.isfinite(seg)
        k = int(valid.sum())
        if k < 2:
            continue
        y = seg[valid]
        x = np.arange(len(seg), dtype=np.float64)[valid]
        xm = x.mean()
        ym = y.mean()
        dx = x - xm
        denom = float(np.dot(dx, dx))
        if denom > 1e-12:
            out[t] = np.float32(np.dot(dx, y - ym) / denom)
        else:
            out[t] = np.float32(0.0)
    return out


def _causal_cusum(z_arr: np.ndarray, k: float = 0.5, decay: float = 0.88) -> np.ndarray:
    """Bounded decaying one-sided CUSUM (converges within ~10 days so unseen cold-start assets match known assets)."""
    n = len(z_arr)
    out = np.zeros(n, dtype=np.float32)
    s = 0.0
    for t in range(n):
        v = z_arr[t]
        if np.isfinite(v):
            s = max(0.0, decay * s + float(v) - k)
        out[t] = np.float32(s)
    return out


def _causal_consec_rise(arr: np.ndarray) -> np.ndarray:
    """Count of consecutive days with strict upward change (resetting on drop or NaN)."""
    n = len(arr)
    out = np.zeros(n, dtype=np.float32)
    streak = 0
    for t in range(1, n):
        if np.isfinite(arr[t]) and np.isfinite(arr[t - 1]) and arr[t] > arr[t - 1]:
            streak += 1
        else:
            streak = 0
        out[t] = np.float32(streak)
    return out


def _causal_eb_deviation(arr: np.ndarray, z_arr: np.ndarray | None = None, prior_days: float = 10.0) -> np.ndarray:
    """Robust Empirical Bayes cold-start deviation from the asset's OWN past healthy mean (shrunk toward 0).

    Uses strictly past values [0..t-1]. When z_arr is provided, skips extreme spiking days (|z| > 2.5)
    when updating the running baseline so an unseen asset that enters test mid-degradation NEVER
    poisons its own baseline!
    """
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float32)
    running_sum = 0.0
    running_cnt = 0
    for t in range(n):
        v = arr[t]
        if np.isfinite(v):
            if running_cnt > 0:
                eb_mean = (running_cnt / (running_cnt + prior_days)) * (running_sum / running_cnt)
            else:
                eb_mean = 0.0
            out[t] = np.float32(v - eb_mean)
            # Only absorb healthy-looking days into the asset's personal baseline
            is_healthy_day = True
            if z_arr is not None and np.isfinite(z_arr[t]) and abs(float(z_arr[t])) > 2.5:
                is_healthy_day = False
            if is_healthy_day:
                running_sum += float(v)
                running_cnt += 1
    return out


@dataclass
class CausalFeatureEngine:
    schema: ResolvedSchema
    cfg: dict[str, Any]
    asset_type_map: dict[str, int] = field(default_factory=dict)
    feature_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    residual_model: CounterfactualResidualModel | None = None
    peer_columns: list[str] = field(default_factory=list, init=False)

    def fit_transform(self, train_df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit residual model & category encodings strictly on train_df, return (X_train, residuals_train)."""
        if train_df.empty:
            raise ValueError("Cannot fit features on empty training data")
        atype_col = self.schema.col("asset_type")
        if atype_col and atype_col in train_df.columns:
            cats = sorted(train_df[atype_col].dropna().astype(str).unique().tolist())
            self.asset_type_map = {c: i for i, c in enumerate(cats)}

        self.residual_model = CounterfactualResidualModel(schema=self.schema)
        res_df = self.residual_model.fit_transform_train(train_df, seed=seed)
        X = self._build_features(train_df, res_df, fit_schema=True)
        self.peer_columns = []
        X = self._with_peers(X, train_df, fit=True)
        return X, res_df

    def _with_peers(self, features, rows, history=None, *, fit=False):
        if not self.cfg.get('features', {}).get('use_same_date_peers', False):
            return features
        from src.peer_features import build_peer_features

        base = features.drop(columns=getattr(self, 'peer_columns', []), errors='ignore')
        if rows.empty:
            return features
        combined = pd.concat([base, build_peer_features(rows, self.schema, history=history)], axis=1)
        if fit:
            self.peer_columns = [col for col in combined.columns if col.startswith('peer_z__')]
            self.feature_columns = list(combined.columns)
        return combined.reindex(columns=self.feature_columns)

    def transform(
        self,
        df: pd.DataFrame,
        history_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Transform val/test data strictly causally.

        If `history_df` is provided (e.g., past rows from train strictly BEFORE df's dates for known assets),
        rolling/EWM/CUSUM windows smoothly continue from history without leaking any future data.
        Only rows belonging to `df` are returned, in the EXACT original index order of `df`.
        """
        assert self.residual_model is not None, "Call fit_transform() before transform()"
        if history_df is not None and len(history_df) > 0:
            date_col = self.schema.col("date")
            aid_col = self.schema.col("asset_id")
            hist_sub = history_df.iloc[past_history_mask(df, history_df, aid_col, date_col)].copy()

            if len(hist_sub) > 0:
                hist_sub["__is_target_row__"] = False
                df_copy = df.copy()
                df_copy["__is_target_row__"] = True
                df_copy["__orig_pos__"] = np.arange(len(df_copy))
                hist_sub["__orig_pos__"] = -1

                # Keep target-only sensors and repair metadata; absent history
                # values remain missing instead of erasing the entire column.
                combined = pd.concat([hist_sub, df_copy], ignore_index=True, sort=False)
                res_comb = self.residual_model.transform(combined)
                X_comb = self._build_features(combined, res_comb, fit_schema=False)

                mask = combined["__is_target_row__"].to_numpy(dtype=bool)
                order = np.argsort(combined.loc[mask, "__orig_pos__"].to_numpy())
                X_out = X_comb.loc[mask].iloc[order].copy()
                res_out = res_comb.loc[mask].iloc[order].copy()
                X_out.index = df.index
                res_out.index = df.index
                return self._with_peers(X_out, df, history_df), res_out

        res_df = self.residual_model.transform(df)
        X = self._build_features(df, res_df, fit_schema=False)
        return self._with_peers(X, df), res_df

    def _build_features(
        self,
        df: pd.DataFrame,
        res_df: pd.DataFrame,
        fit_schema: bool = False,
    ) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(index=df.index, columns=self.feature_columns, dtype=np.float32)
        aid_col = self.schema.col("asset_id")
        date_col = self.schema.col("date")
        atype_col = self.schema.col("asset_type")
        dsr_col = self.schema.col("days_since_repair")
        comm_col = self.schema.col("commission_date")

        work = df.copy()
        work["__orig_idx__"] = np.arange(len(work))
        work["__dt__"] = pd.to_datetime(work[date_col])
        work = work.sort_values([aid_col, "__dt__", "__orig_idx__"]).reset_index(drop=True)
        res_sorted = res_df.iloc[work["__orig_idx__"].to_numpy()].reset_index(drop=True)
        observed_residuals = res_sorted.copy()

        feat: dict[str, np.ndarray | pd.Series] = {}

        # --- 1. Static / Operational Context Features (NO asset_id, NO raw calendar doy overfit!) ---
        if atype_col and atype_col in work.columns:
            atype_str = work[atype_col].astype(str)
            feat["asset_type_code"] = atype_str.map(self.asset_type_map).fillna(-1).astype(np.int32)
            for cname, cid in self.asset_type_map.items():
                feat[f"is_type_{cname}"] = (atype_str == cname).astype(np.float32)

        if comm_col and comm_col in work.columns:
            comm_dt = pd.to_datetime(work[comm_col], errors="coerce")
            feat["asset_age_years"] = ((work["__dt__"] - comm_dt).dt.days / 365.25).astype(np.float32)

        for col in self.schema.context_cols:
            if col in work.columns:
                feat[f"raw__{col}"] = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float32)

        for sensor in self.schema.primary_sensor_cols:
            if sensor in work.columns:
                feat[f"raw__{sensor}"] = pd.to_numeric(work[sensor], errors="coerce").to_numpy(dtype=np.float32)

        # Attach counterfactual expectations, residuals, and type-normalized z-scores
        for col in res_sorted.columns:
            feat[col] = res_sorted[col].to_numpy(dtype=np.float32)

        # --- 2. Repair-Aware Cycle Segmentation (strictly causal, invariant to unseen observation length!) ---
        if dsr_col and dsr_col in work.columns:
            dsr = pd.to_numeric(work[dsr_col], errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
            feat["days_since_repair"] = dsr
            feat["log_days_since_repair"] = np.log1p(np.maximum(0.0, dsr)).astype(np.float32)
            feat["just_repaired_3d"] = (dsr <= 3).astype(np.float32)
            feat["just_repaired_7d"] = (dsr <= 7).astype(np.float32)

            cycle_id = repair_cycle_ids(work, aid_col, date_col, dsr_col)
            work["__cycle_key__"] = work[aid_col].astype(str) + "__c" + pd.Series(cycle_id).astype(str)
        else:
            dsr = None
            work["__cycle_key__"] = work[aid_col].astype(str)

        # History-length-invariant operating intensity (identical distribution for known & unseen assets!)
        op_col = self.schema.col("operating_hours")
        if op_col and op_col in work.columns:
            op_vals = pd.to_numeric(work[op_col], errors="coerce").fillna(20.0)
            mean_op_14d = (
                op_vals.groupby(work["__cycle_key__"], sort=False).rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)
            )
            feat["op_hours_mean_14d"] = mean_op_14d
            if dsr is not None:
                feat["est_cycle_op_hours"] = (mean_op_14d * dsr).astype(np.float32)
        st_col = self.schema.col("starts")
        if st_col and st_col in work.columns:
            st_vals = pd.to_numeric(work[st_col], errors="coerce").fillna(0.0)
            feat["starts_mean_7d"] = (
                st_vals.groupby(work["__cycle_key__"], sort=False).rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
            )
            feat["starts_mean_14d"] = (
                st_vals.groupby(work["__cycle_key__"], sort=False).rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)
            )

        # Strictly causal forward-fill (up to 3 days inside repair cycle) so ~1.5% random dropouts
        # never blind residuals, rolling diffs, or physics ratios! (Structural NaNs stay NaN.)
        cycle_grp_key = work["__cycle_key__"]
        for c in list(res_sorted.columns):
            res_sorted[c] = res_sorted[c].groupby(cycle_grp_key, sort=False).ffill(limit=3)
            feat[f"{c}_ffill"] = res_sorted[c].to_numpy(dtype=np.float32)
        for s in self.schema.primary_sensor_cols + self.schema.context_cols:
            # Normalize every batch the same way. A later NaN must not decide
            # whether an earlier nonnumeric dropout is converted/forward filled.
            if s in work.columns:
                work[s] = pd.to_numeric(work[s], errors="coerce").groupby(cycle_grp_key, sort=False).ffill(limit=3)

        # --- 3. Causal Rolling Trends, Acceleration, Volatility, CUSUM & EB Shrinkage ---
        windows = list(self.cfg.get("features", {}).get("rolling_windows", [3, 7, 14, 21]))
        eb_prior = float(self.cfg.get("features", {}).get("eb_prior_days", 10.0))
        cusum_k = float(self.cfg.get("features", {}).get("cusum_k", 0.5))

        # Select key residual & z-score columns for full multi-scale temporal feature extraction
        key_sensors = [
            s for s in self.schema.primary_sensor_cols if f"res__{s}" in res_sorted.columns
        ]
        # Also include load_pct & nominal current ratio in temporal dynamics (overload persistence!)
        load_col = self.schema.col("load_pct")
        curr_col = self.schema.col("current")
        nom_curr_col = self.schema.col("nominal_current")
        temporal_targets: list[tuple[str, pd.Series, pd.Series | None]] = []
        for s in key_sensors:
            temporal_targets.append((f"res_{s}", res_sorted[f"res__{s}"], res_sorted[f"z__{s}"]))
        if load_col and load_col in work.columns:
            load_s = pd.to_numeric(work[load_col], errors="coerce")
            temporal_targets.append(("load_pct", load_s, None))
            ck = work["__cycle_key__"]
            for l_thr in (90.0, 95.0, 100.0):
                l_flag = pd.Series((load_s.to_numpy(dtype=np.float32) > l_thr).astype(np.float32))
                l_grp = l_flag.groupby(ck, sort=False)
                feat[f"load__frac_gt{int(l_thr)}_7d"] = l_grp.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
                if l_thr >= 95.0:
                    feat[f"load__frac_gt{int(l_thr)}_14d"] = l_grp.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)
        if curr_col and nom_curr_col and curr_col in work.columns and nom_curr_col in work.columns:
            c_ratio = pd.to_numeric(work[curr_col], errors="coerce") / (
                pd.to_numeric(work[nom_curr_col], errors="coerce").replace(0.0, np.nan)
            )
            temporal_targets.append(("curr_ratio", c_ratio, None))
            ck = work["__cycle_key__"]
            for c_thr, tag in [(0.95, "095"), (1.00, "100")]:
                c_flag = pd.Series((c_ratio.to_numpy(dtype=np.float32) > c_thr).astype(np.float32))
                c_grp = c_flag.groupby(ck, sort=False)
                feat[f"curr_ratio__frac_gt{tag}_7d"] = c_grp.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
                feat[f"curr_ratio__frac_gt{tag}_14d"] = c_grp.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)

        cycle_keys = work["__cycle_key__"].to_numpy()
        # Find contiguous slice boundaries for fast numpy group iteration (work is sorted by asset_id, date!)
        # Wait: within an asset_id, cycle_id is monotonically non-decreasing, so cycle_keys are contiguous!
        change_idx = np.flatnonzero(cycle_keys[1:] != cycle_keys[:-1]) + 1
        bounds = np.concatenate([[0], change_idx, [len(work)]])

        for name, series, z_series in temporal_targets:
            vals = series.to_numpy(dtype=np.float64)
            s_pd = pd.Series(vals)
            grp = s_pd.groupby(work["__cycle_key__"], sort=False)

            # Fast Cython-vectorized causal rolling stats & EWM (contiguous sorted groups -> exact row order!)
            for w in windows:
                roll = grp.rolling(w, min_periods=1)
                r_mean = roll.mean().to_numpy(dtype=np.float32)
                r_std = grp.rolling(w, min_periods=2).std().to_numpy(dtype=np.float32)
                feat[f"{name}__mean_{w}d"] = r_mean
                feat[f"{name}__std_{w}d"] = r_std
                if w in (7, 14):
                    r_max = roll.max().to_numpy(dtype=np.float32)
                    r_min = roll.min().to_numpy(dtype=np.float32)
                    feat[f"{name}__max_{w}d"] = r_max
                    feat[f"{name}__range_{w}d"] = (r_max - r_min).astype(np.float32)
                if w == 7:
                    feat[f"{name}__diff_mean7"] = (vals.astype(np.float32) - r_mean)

            ewm3 = grp.ewm(span=3, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float32)
            ewm14 = grp.ewm(span=14, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float32)
            feat[f"{name}__ewm3_minus_14"] = (ewm3 - ewm14).astype(np.float32)

            # Lag differences (1d, 3d, 7d) inside repair cycle
            lag1 = grp.shift(1).to_numpy(dtype=np.float32)
            lag3 = grp.shift(3).to_numpy(dtype=np.float32)
            lag7 = grp.shift(7).to_numpy(dtype=np.float32)
            feat[f"{name}__delta_1d"] = (vals.astype(np.float32) - lag1)
            feat[f"{name}__delta_3d"] = (vals.astype(np.float32) - lag3)
            feat[f"{name}__delta_7d"] = (vals.astype(np.float32) - lag7)

            # Fast numpy causal slopes (3d, 7d, 14d), acceleration, 7d projection, EB shrinkage, consecutive rise, CUSUM
            slope3 = np.full(len(work), np.nan, dtype=np.float32)
            slope7 = np.full(len(work), np.nan, dtype=np.float32)
            slope14 = np.full(len(work), np.nan, dtype=np.float32)
            eb_dev = np.full(len(work), np.nan, dtype=np.float32)
            consec = np.zeros(len(work), dtype=np.float32)
            cusum_arr = np.zeros(len(work), dtype=np.float32) if z_series is not None else None
            z_vals = z_series.to_numpy(dtype=np.float64) if z_series is not None else None

            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                seg = vals[b0:b1]
                z_seg = z_vals[b0:b1] if z_vals is not None else None
                slope3[b0:b1] = _causal_rolling_slope(seg, 3)
                slope7[b0:b1] = _causal_rolling_slope(seg, 7)
                slope14[b0:b1] = _causal_rolling_slope(seg, 14)
                eb_dev[b0:b1] = _causal_eb_deviation(seg, z_arr=z_seg, prior_days=eb_prior)
                consec[b0:b1] = _causal_consec_rise(seg)
                if z_seg is not None and cusum_arr is not None:
                    cusum_arr[b0:b1] = _causal_cusum(z_seg, k=cusum_k)

            feat[f"{name}__slope_3d"] = slope3
            feat[f"{name}__slope_7d"] = slope7
            feat[f"{name}__slope_14d"] = slope14
            feat[f"{name}__accel_7_14"] = (slope7 - slope14).astype(np.float32)
            feat[f"{name}__accel_3_14"] = (slope3 - slope14).astype(np.float32)
            # Relative excursion magnitude; both windows end at the current observation.
            abs_grp = pd.Series(np.abs(vals)).groupby(work["__cycle_key__"], sort=False)
            recent_excursion = abs_grp.rolling(3, min_periods=1).max().to_numpy(dtype=np.float32)
            baseline = abs_grp.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)
            feat[f"{name}__excursion_ratio_3_14"] = recent_excursion / np.maximum(baseline, 1e-4)
            feat[f"{name}__proj_7d"] = (vals.astype(np.float32) + 7.0 * np.nan_to_num(slope7, nan=0.0)).astype(np.float32)
            feat[f"{name}__proj_quad_7d"] = (
                vals.astype(np.float32)
                + 7.0 * np.nan_to_num(slope7, nan=0.0)
                + 12.0 * np.nan_to_num(slope3 - slope14, nan=0.0)
            ).astype(np.float32)
            feat[f"{name}__eb_dev"] = eb_dev
            feat[f"{name}__consec_rise"] = consec

            if z_series is not None and cusum_arr is not None:
                # Asset-personal EB z-score using strictly train-fitted sensor residual std (100% causal, zero leakage!)
                z_np = z_series.to_numpy(dtype=np.float32)
                sensor_key = name[4:] if name.startswith("res_") else name
                # A dropout is not evidence of another abnormal day, even when the
                # trend inputs are forward filled. Calendar gaps also reset the run.
                observed_z = observed_residuals[f"z__{sensor_key}"].to_numpy(dtype=np.float64)
                streaks = np.zeros(len(work), dtype=np.float32)
                dates = work["__dt__"].to_numpy(dtype="datetime64[D]")
                for b0, b1 in zip(bounds[:-1], bounds[1:]):
                    run = 0
                    for pos in range(b0, b1):
                        consecutive = pos > b0 and dates[pos] - dates[pos - 1] == np.timedelta64(1, "D")
                        run = (run + 1 if consecutive else 1) if np.isfinite(observed_z[pos]) and observed_z[pos] > 2.0 else 0
                        streaks[pos] = run
                feat[f"{name}__days_above_2sigma_streak"] = streaks
                g_std = float(self.residual_model.global_residual_std.get(sensor_key, 1.0)) if self.residual_model else 1.0
                within_scale = max(1e-4, g_std * 0.72)
                z_eb = (eb_dev / within_scale).astype(np.float32)
                feat[f"{name}__z_eb"] = z_eb
                feat[f"{name}__cusum"] = cusum_arr
                above_15 = (z_np > 1.5).astype(np.float32)
                above_25 = (z_np > 2.5).astype(np.float32)
                above_eb2 = (z_eb > 2.0).astype(np.float32)
                feat[f"{name}__frac_z15_7d"] = (
                    pd.Series(above_15)
                    .groupby(work["__cycle_key__"], sort=False)
                    .rolling(7, min_periods=1)
                    .mean()
                    .to_numpy(dtype=np.float32)
                )
                feat[f"{name}__frac_z25_14d"] = (
                    pd.Series(above_25)
                    .groupby(work["__cycle_key__"], sort=False)
                    .rolling(14, min_periods=1)
                    .mean()
                    .to_numpy(dtype=np.float32)
                )
                feat[f"{name}__frac_zeb2_7d"] = (
                    pd.Series(above_eb2)
                    .groupby(work["__cycle_key__"], sort=False)
                    .rolling(7, min_periods=1)
                    .mean()
                    .to_numpy(dtype=np.float32)
                )

        # --- 4. Domain Physics Interactions for ALL 7 Fault Classes ---
        self._add_physics_features(work, res_sorted, feat, bounds=bounds)

        X_sorted = pd.DataFrame(feat)
        # Restore EXACT original row ordering of df!
        inv_order = np.argsort(work["__orig_idx__"].to_numpy())
        X = X_sorted.iloc[inv_order].reset_index(drop=True)
        X.index = df.index

        # Replace +/-inf with NaN cleanly
        X = X.replace([np.inf, -np.inf], np.nan)

        if fit_schema:
            self.feature_columns = list(X.columns)
            self.categorical_columns = ["asset_type_code"] if "asset_type_code" in X.columns else []
        else:
            X = X.reindex(columns=self.feature_columns)

        return X

    def _add_physics_features(
        self,
        work: pd.DataFrame,
        res_sorted: pd.DataFrame,
        feat: dict[str, np.ndarray | pd.Series],
        bounds: np.ndarray | None = None,
    ) -> None:
        eps = 1e-4

        def resolve_col(role: str) -> str | None:
            col = self.schema.col(role)
            if col and col in work.columns:
                return col
            aliases = {
                "oil_temp": ("oil_temp", "oil_temp_c", "oil_temperature_c", "oil_temperature", "gearbox_oil_temp_c", "gearbox_oil_temperature_c"),
                "vib_hf": ("vibration_hf_g", "vibration_high_mm_s", "vib_hf", "vibration_hf"),
            }
            return next((c for c in aliases.get(role, ()) if c in work.columns), None)

        def raw(role: str) -> np.ndarray | None:
            col = resolve_col(role)
            if col and col in work.columns:
                return pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float32)
            return None

        def zval(role: str) -> np.ndarray | None:
            col = resolve_col(role)
            if col and f"z__{col}" in res_sorted.columns:
                return res_sorted[f"z__{col}"].to_numpy(dtype=np.float32)
            return None

        def slope7(role: str) -> np.ndarray | None:
            col = resolve_col(role)
            key = f"res_{col}__slope_7d" if col else None
            if key and key in feat:
                return np.asarray(feat[key], dtype=np.float32)
            return None

        bt = raw("bearing_temp_mean")
        bt_max = raw("bearing_temp_max")
        wt = raw("winding_temp_mean")
        wt_max = raw("winding_temp_max")
        ct = raw("coupling_temp")
        amb = raw("ambient_temp")
        vib = raw("vib_mean")
        vib_max = raw("vib_max")
        v1x = raw("vib_1x")
        v2x = raw("vib_2x")
        vhf = raw("vib_hf")
        curr = raw("current")
        nom_curr = raw("nominal_current")
        load = raw("load_pct")
        rpm = raw("rpm")
        nom_rpm = raw("nominal_rpm")
        press = raw("pressure")
        flow = raw("flow")
        power = raw("nominal_power")
        starts = raw("starts")
        hours = raw("operating_hours")

        z_bt = zval("bearing_temp_mean")
        z_wt = zval("winding_temp_mean")
        z_ct = zval("coupling_temp")
        z_vib = zval("vib_mean")
        z_v1x = zval("vib_1x")
        z_v2x = zval("vib_2x")
        z_vhf = zval("vib_hf")
        z_curr = zval("current")
        z_press = zval("pressure")
        z_flow = zval("flow")

        # 1) Thermal rises over ambient & peak spreads (including coupling_temp!)
        if bt is not None and amb is not None:
            feat["phys__bt_minus_ambient"] = bt - amb
        if wt is not None and amb is not None:
            feat["phys__wt_minus_ambient"] = wt - amb
        if ct is not None and amb is not None:
            feat["phys__ct_minus_ambient"] = ct - amb
        if ct is not None and bt is not None:
            feat["phys__ct_minus_bt"] = ct - bt
        if wt is not None and bt is not None:
            feat["phys__wt_minus_bt"] = wt - bt
        if bt is not None and bt_max is not None:
            feat["phys__bt_peak_spread"] = bt_max - bt
        if wt is not None and wt_max is not None:
            feat["phys__wt_peak_spread"] = wt_max - wt

        # 2) Bearing wear vs Lubrication loss separator!
        if z_bt is not None and z_vib is not None:
            feat["phys__bearing_wear_idx"] = np.minimum(z_bt, z_vib)
            feat["phys__bearing_wear_prod"] = np.maximum(0.0, z_bt) * np.maximum(0.0, z_vib)
            feat["phys__lubrication_loss_idx"] = z_bt - z_vib
            feat["phys__lubrication_ratio"] = z_bt / (np.abs(z_vib) + 0.5)
        if z_bt is not None and z_vhf is not None:
            feat["phys__bearing_wear_hf_idx"] = np.minimum(z_bt, z_vhf)
            feat["phys__bearing_wear_hf_sum"] = z_bt + z_vhf

        s_bt, s_vib = slope7("bearing_temp_mean"), slope7("vib_mean")
        if s_bt is not None and s_vib is not None:
            feat["phys__slope_bt_minus_vib"] = s_bt - s_vib
            feat["phys__slope_bt_and_vib"] = np.minimum(s_bt, s_vib)

        # 3) Imbalance (1X frequency dominance) & Misalignment (2X + coupling_temp!)
        if vib is not None and vib_max is not None:
            feat["phys__vib_crest_factor"] = vib_max / (vib + eps)
        if v1x is not None and vib is not None:
            feat["phys__v1x_share"] = v1x / (vib + eps)
            if rpm is not None:
                feat["phys__imbalance_centrifugal"] = v1x / ((rpm / 1000.0) ** 2 + eps)
        if v2x is not None and v1x is not None:
            feat["phys__v2x_to_v1x"] = v2x / (v1x + eps)
        if vhf is not None and vib is not None:
            feat["phys__vhf_share"] = vhf / (vib + eps)
        if z_v1x is not None and z_v2x is not None and z_vhf is not None:
            feat["phys__v1x_dominance_z"] = z_v1x - np.maximum(z_v2x, z_vhf)
            feat["phys__v2x_dominance_z"] = z_v2x - np.maximum(z_v1x, z_vhf)
            feat["phys__vhf_dominance_z"] = z_vhf - np.maximum(z_v1x, z_v2x)
        if z_v2x is not None and z_ct is not None:
            feat["phys__misalignment_idx"] = np.minimum(z_v2x, z_ct)
            feat["phys__misalignment_sum"] = z_v2x + z_ct
            s_ct, s_v2x = slope7("coupling_temp"), slope7("vib_2x")
            if s_ct is not None and s_v2x is not None:
                feat["phys__slope_misalignment"] = np.minimum(s_ct, s_v2x)
        elif z_v2x is not None and z_bt is not None:
            feat["phys__misalignment_idx"] = np.minimum(z_v2x, z_bt)

        # 4) Winding overheat (thermal rise per I^2 at normal load) & Nominal electrical/RPM ratios
        if curr is not None and nom_curr is not None:
            curr_ratio = curr / (nom_curr + eps)
            feat["phys__current_ratio_nom"] = curr_ratio
            if load is not None:
                feat["phys__current_ratio_vs_load"] = curr_ratio / (load / 100.0 + 0.05)
        if rpm is not None and nom_rpm is not None:
            feat["phys__rpm_ratio_nom"] = rpm / (nom_rpm + eps)
            feat["phys__rpm_slip"] = (nom_rpm - rpm) / (nom_rpm + 1.0)
        if wt is not None and amb is not None and curr is not None:
            feat["phys__thermal_impedance"] = (wt - amb) / ((curr / 100.0) ** 2 + 0.1)
        if z_wt is not None and load is not None:
            load_excess = np.maximum(0.0, (load - 80.0) / 10.0)
            feat["phys__winding_overheat_normal_load"] = z_wt - load_excess
            if z_curr is not None:
                feat["phys__winding_vs_current_z"] = z_wt - z_curr

        # 5) Overload (high load + current/nominal_current + winding/bearing temp)
        if load is not None:
            feat["phys__load_over_85"] = np.maximum(0.0, load - 85.0)
            feat["phys__load_over_95"] = np.maximum(0.0, load - 95.0)
            if curr is not None and nom_curr is not None:
                feat["phys__overload_exact"] = (load - 100.0) / 25.0 + (curr / (nom_curr + eps) - 1.0)
            if curr is not None and power is not None:
                feat["phys__current_per_kw"] = curr / (power + eps)
                feat["phys__current_per_load"] = curr / (load + 1.0)
            if z_bt is not None:
                feat["phys__overload_load_temp"] = np.minimum((load - 80.0) / 12.0, z_bt)
            if z_curr is not None and z_wt is not None:
                feat["phys__overload_joint_idx"] = np.minimum(
                    (load - 75.0) / 12.0, np.minimum(z_curr, z_wt)
                )
            # Razor-sharp separators for residual confusion pairs — NaN-safe for gearbox (no winding/current)!
            if z_bt is not None:
                z_wt_safe = np.nan_to_num(z_wt, nan=0.0) if z_wt is not None else np.zeros_like(z_bt)
                curr_exc = (
                    np.nan_to_num(curr / (nom_curr + eps) - 0.90, nan=0.0)
                    if (curr is not None and nom_curr is not None)
                    else np.zeros_like(z_bt)
                )
                lube_vs_ov = z_bt - 0.8 * z_wt_safe - 1.8 * np.maximum(0.0, (load - 85.0) / 15.0) - 2.5 * np.maximum(0.0, curr_exc)
                feat["phys__lube_vs_overload"] = lube_vs_ov
                feat["phys__lube_vs_overload_mean7d"] = (
                    pd.Series(lube_vs_ov)
                    .groupby(work["__cycle_key__"], sort=False)
                    .rolling(7, min_periods=1)
                    .mean()
                    .to_numpy(dtype=np.float32)
                )
                if z_vhf is not None:
                    feat["phys__overload_vs_cavitation"] = (
                        (load - 85.0) / 15.0 + z_bt + z_wt_safe + 2.0 * curr_exc - 2.2 * z_vhf
                    )
            if "phys__overload_exact" in feat:
                feat["phys__overload_exact_mean7d"] = (
                    pd.Series(feat["phys__overload_exact"])
                    .groupby(work["__cycle_key__"], sort=False)
                    .rolling(7, min_periods=1)
                    .mean()
                    .to_numpy(dtype=np.float32)
                )

        # 6) Cavitation (pump-only: pressure/flow drop & instability + HF vibration WITHOUT bearing heat!)
        if press is not None and flow is not None:
            p_col = self.schema.col("pressure")
            f_col = self.schema.col("flow")
            p_std7 = feat.get(f"res_{p_col}__std_7d")
            f_std7 = feat.get(f"res_{f_col}__std_7d")
            if p_std7 is not None and f_std7 is not None:
                feat["phys__cavitation_instability"] = (
                    np.asarray(p_std7, dtype=np.float32) / (np.abs(press) + 0.5)
                    + np.asarray(f_std7, dtype=np.float32) / (np.abs(flow) + 0.05)
                )
                if z_vhf is not None:
                    feat["phys__cavitation_joint"] = feat["phys__cavitation_instability"] * np.maximum(0.0, z_vhf + 1.0)
            if rpm is not None:
                feat["phys__pump_flow_per_rpm"] = flow / (rpm + eps)
                feat["phys__pump_press_per_rpm2"] = press / ((rpm / 1000.0) ** 2 + eps)
            if z_press is not None and z_flow is not None:
                feat["phys__cavitation_drop"] = -(z_press + z_flow) * 0.5
                if z_vhf is not None and z_bt is not None:
                    # Separates pump cavitation (HF vib + press/flow drop, cool bearing) from pump bearing_wear!
                    feat["phys__cavitation_vs_bearing"] = z_vhf - z_bt - 0.8 * (z_press + z_flow)
            s_p, s_f = slope7("pressure"), slope7("flow")
            if s_p is not None and s_f is not None:
                feat["phys__cavitation_drop_trend"] = -(s_p + s_f)

        # 7) Starts intensity & global anomaly severity summary across all z-scores
        # V4 separators retain NaN for unavailable structural sensors (e.g. a gearbox
        # has no winding), rather than inventing a normal electrical measurement.
        nan_values = np.full(len(work), np.nan, dtype=np.float32)
        feat["phys__overload_vs_lube_v4"] = nan_values.copy()
        feat["phys__pump_cav_vs_overload"] = nan_values.copy()

        def mean_cycle(values: np.ndarray, window: int) -> np.ndarray:
            return pd.Series(values).groupby(work["__cycle_key__"], sort=False).rolling(window, min_periods=1).mean().to_numpy(dtype=np.float32)

        sustained = None
        if load is not None and curr is not None and nom_curr is not None:
            ratio = curr / np.where(np.abs(nom_curr) > eps, nom_curr, np.nan)
            high_load = np.where(np.isfinite(load), (load > 95.0).astype(np.float32), np.nan)
            persistence3 = mean_cycle(high_load, 3)
            persistence7 = mean_cycle(high_load, 7)
            sustained = (mean_cycle(np.maximum(ratio - .9, 0), 3) + mean_cycle(np.maximum(ratio - .9, 0), 7)) * 2.5 + .5 * (persistence3 + persistence7)
            oil = raw("oil_temp")
            if bt is not None and wt is not None and oil is not None:
                # Raw oil slopes cover aliases that were not residual-model targets.
                oil_slope = np.full(len(work), np.nan, dtype=np.float32)
                winding_slope = np.full(len(work), np.nan, dtype=np.float32)
                for _, group in work.groupby("__cycle_key__", sort=False):
                    idx = group.index.to_numpy()
                    oil_slope[idx] = _causal_rolling_slope(oil[idx], 7)
                    winding_slope[idx] = _causal_rolling_slope(wt[idx], 7)
                feat["phys__overload_vs_lube_v4"] = sustained - np.maximum(bt - oil, 0) / 20.0 + (winding_slope - oil_slope) / 5.0
        if sustained is not None and z_press is not None and z_flow is not None and z_vhf is not None and press is not None and flow is not None:
            score = -.5 * (z_press + z_flow) + np.maximum(z_vhf, 0) - sustained
            atype_col = self.schema.col("asset_type")
            if atype_col and atype_col in work:
                is_pump = work[atype_col].astype(str).str.contains("pump|насос", case=False, regex=True).to_numpy()
                score = np.where(is_pump, score, np.nan)
            feat["phys__pump_cav_vs_overload"] = score.astype(np.float32)

        if starts is not None and hours is not None:
            feat["phys__starts_rate"] = starts / (np.log1p(np.maximum(0.0, hours)) + 1.0)

        z_cols = [c for c in res_sorted.columns if c.startswith("z__")]
        if z_cols:
            z_mat = res_sorted[z_cols].to_numpy(dtype=np.float32)
            with np.errstate(all="ignore"):
                z_max = np.nanmax(z_mat, axis=1)
                z_abs_max = np.nanmax(np.abs(z_mat), axis=1)
                feat["global__z_max"] = z_max
                feat["global__z_min"] = np.nanmin(z_mat, axis=1)
                feat["global__z_abs_max"] = z_abs_max
                feat["global__z_l2"] = np.sqrt(np.nansum(np.square(z_mat), axis=1))
                feat["global__z_gt2_count"] = np.nansum(np.abs(z_mat) > 2.0, axis=1).astype(np.float32)

            # Global RUL-clock features: HOW LONG & HOW FAST has the worst anomaly been accelerating?
            # Directly separates early ramp (t-14..t-8, healthy) from failure window (t-7..t-1, fault)!
            ck = work["__cycle_key__"]
            zmax_s = pd.Series(z_max)
            zmax_grp = zmax_s.groupby(ck, sort=False)
            feat["global__zmax_mean_7d"] = zmax_grp.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
            feat["global__zmax_mean_14d"] = zmax_grp.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)
            feat["global__zmax_mean_21d"] = zmax_grp.rolling(21, min_periods=1).mean().to_numpy(dtype=np.float32)
            feat["global__zmax_delta_7d"] = (z_max - zmax_grp.shift(7).to_numpy(dtype=np.float32))
            feat["global__zmax_delta_14d"] = (z_max - zmax_grp.shift(14).to_numpy(dtype=np.float32))
            feat["global__zmax_ewm3_minus_14"] = (
                zmax_grp.ewm(span=3, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float32)
                - zmax_grp.ewm(span=14, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float32)
            )
            for thr, tag in [(1.5, "15"), (2.5, "25"), (4.0, "40")]:
                flag = pd.Series((z_abs_max > thr).astype(np.float32))
                fgrp = flag.groupby(ck, sort=False)
                # Use fractional rate (mean over window) instead of unbounded raw sum -> cold-start invariant!
                feat[f"global__frac_z{tag}_7d"] = fgrp.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
                feat[f"global__frac_z{tag}_14d"] = fgrp.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)
                feat[f"global__frac_z{tag}_21d"] = fgrp.rolling(21, min_periods=1).mean().to_numpy(dtype=np.float32)

        cusum_cols = [k for k in feat if k.endswith("__cusum")]
        if cusum_cols:
            c_mat = np.column_stack([np.asarray(feat[k], dtype=np.float32) for k in cusum_cols])
            with np.errstate(all="ignore"):
                feat["global__max_cusum"] = np.nanmax(c_mat, axis=1)
                feat["global__sum_cusum"] = np.nansum(c_mat, axis=1)

        zeb_cols = [k for k in feat if k.endswith("__z_eb")]
        if zeb_cols:
            zeb_mat = np.column_stack([np.asarray(feat[k], dtype=np.float32) for k in zeb_cols])
            with np.errstate(all="ignore"):
                feat["global__zeb_max"] = np.nanmax(zeb_mat, axis=1)
                feat["global__zeb_abs_max"] = np.nanmax(np.abs(zeb_mat), axis=1)
                feat["global__zeb_l2"] = np.sqrt(np.nansum(np.square(zeb_mat), axis=1))

        # --- 8. V5 Physics: Overload vs Lube vs Winding, Pure Pump Cavitation & RUL Horizon Clocks ---
        ck = work["__cycle_key__"]
        if bounds is None:
            ck_arr = ck.to_numpy()
            change_idx = np.flatnonzero(ck_arr[1:] != ck_arr[:-1]) + 1
            bounds = np.concatenate([[0], change_idx, [len(work)]])

        def _op_z(role: str) -> np.ndarray | None:
            col = resolve_col(role)
            if col and f"op_z__{col}" in res_sorted.columns:
                return res_sorted[f"op_z__{col}"].to_numpy(dtype=np.float32)
            return None

        def _eb_cycle(arr: np.ndarray, z_guide: np.ndarray | None = None) -> np.ndarray:
            out = np.full(len(work), np.nan, dtype=np.float32)
            arr64 = np.asarray(arr, dtype=np.float64)
            z64 = np.asarray(z_guide, dtype=np.float64) if z_guide is not None else None
            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                out[b0:b1] = _causal_eb_deviation(arr64[b0:b1], z_arr=z64[b0:b1] if z64 is not None else None, prior_days=10.0)
            return out

        def _slope7_cycle(arr: np.ndarray) -> np.ndarray:
            out = np.full(len(work), np.nan, dtype=np.float32)
            arr64 = np.asarray(arr, dtype=np.float64)
            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                out[b0:b1] = _causal_rolling_slope(arr64[b0:b1], 7)
            return out

        def _cusum_cycle(z_arr: np.ndarray, k_thr: float = 0.5) -> np.ndarray:
            out = np.zeros(len(work), dtype=np.float32)
            z64 = np.asarray(z_arr, dtype=np.float64)
            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                out[b0:b1] = _causal_cusum(z64[b0:b1], k=k_thr)
            return out

        def _ewm_cycle(arr: np.ndarray, span: int) -> np.ndarray:
            return pd.Series(arr).groupby(ck, sort=False).ewm(span=span, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float32)

        # 8a) Disjoint thermal-per-load ratios (separates lubrication_loss, overload, winding_overheat even on gearboxes!)
        if load is not None and amb is not None:
            safe_load = np.maximum(load, 15.0)
            if bt is not None:
                bt_ol = ((bt - amb) / safe_load).astype(np.float32)
                feat["phys__bt_over_load"] = bt_ol
                feat["phys__bt_over_load_mean7d"] = mean_cycle(bt_ol, 7)
                feat["phys__bt_over_load_eb"] = _eb_cycle(bt_ol, z_guide=z_bt)
                lube_ov_v5 = (bt_ol - 0.008 * np.maximum(0.0, load - 85.0)).astype(np.float32)
                feat["phys__lube_vs_overload_v5"] = lube_ov_v5
                feat["phys__lube_vs_overload_v5_mean7d"] = mean_cycle(lube_ov_v5, 7)
            if wt is not None:
                wt_ol = ((wt - amb) / safe_load).astype(np.float32)
                feat["phys__wt_over_load"] = wt_ol
                feat["phys__wt_over_load_mean7d"] = mean_cycle(wt_ol, 7)
                feat["phys__wt_over_load_eb"] = _eb_cycle(wt_ol, z_guide=z_wt)
                wind_ov_v5 = (wt_ol - 0.008 * np.maximum(0.0, load - 85.0)).astype(np.float32)
                feat["phys__winding_vs_overload_v5"] = wind_ov_v5
                feat["phys__winding_vs_overload_v5_mean7d"] = mean_cycle(wind_ov_v5, 7)
            if ct is not None:
                feat["phys__ct_over_load"] = ((ct - amb) / safe_load).astype(np.float32)

        # 8b) Unconditioned overload + motor RPM-slip dynamics (fixes load-conditioned residual blindspot!)
        op_z_load = _op_z("load_pct")
        op_z_rpm = _op_z("rpm")
        op_z_curr = _op_z("current")
        op_z_bt = _op_z("bearing_temp_mean")
        op_z_wt = _op_z("winding_temp_mean")
        op_z_slip = (-op_z_rpm).astype(np.float32) if op_z_rpm is not None else None

        if rpm is not None and nom_rpm is not None:
            rpm_slip = ((nom_rpm - rpm) / (nom_rpm + 1.0)).astype(np.float32)
            feat["phys__rpm_slip_eb"] = _eb_cycle(rpm_slip, z_guide=op_z_slip)
            feat["phys__rpm_slip_mean7d"] = mean_cycle(rpm_slip, 7)
            feat["phys__rpm_slip_slope7d"] = _slope7_cycle(rpm_slip)

        if load is not None:
            feat["phys__load_eb_z"] = (_eb_cycle(load, z_guide=op_z_load) / 10.0).astype(np.float32)

        if op_z_load is not None and op_z_slip is not None:
            feat["phys__load_x_slip"] = (np.maximum(0.0, op_z_load) * np.maximum(0.0, op_z_slip)).astype(np.float32)

        ov_terms: list[tuple[np.ndarray, float]] = []
        if op_z_load is not None:
            ov_terms.append((op_z_load, 0.35))
        if op_z_slip is not None:
            ov_terms.append((op_z_slip, 0.25))
        if op_z_curr is not None:
            ov_terms.append((op_z_curr, 0.20))
        if op_z_wt is not None:
            ov_terms.append((op_z_wt, 0.10))
        if op_z_bt is not None:
            ov_terms.append((op_z_bt, 0.10))
        ov_comp = None
        if ov_terms:
            num = np.zeros(len(work), dtype=np.float32)
            den = np.zeros(len(work), dtype=np.float32)
            for arr, w_t in ov_terms:
                fin = np.isfinite(arr)
                num += np.where(fin, arr * w_t, 0.0)
                den += np.where(fin, w_t, 0.0)
            ov_comp = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
            feat["phys__overload_composite_z"] = ov_comp
            feat["phys__overload_composite_ewm3"] = _ewm_cycle(ov_comp, 3)
            feat["phys__overload_composite_ewm7"] = _ewm_cycle(ov_comp, 7)
            feat["phys__overload_composite_slope7d"] = _slope7_cycle(ov_comp)
            feat["phys__overload_composite_cusum"] = _cusum_cycle(ov_comp, k_thr=0.5)
            feat["phys__overload_composite_eb"] = _eb_cycle(ov_comp, z_guide=ov_comp)

        # 8c) Pure pump cavitation physics (pressure drop + HF vib without flat flow dilution!)
        if z_press is not None:
            feat["phys__cavitation_press_only"] = (-z_press).astype(np.float32)
            if z_vhf is not None:
                cav_pv = (z_vhf - z_press).astype(np.float32)
                feat["phys__cavitation_press_vhf"] = cav_pv
                feat["phys__cavitation_press_vhf_ewm7"] = _ewm_cycle(cav_pv, 7)
                feat["phys__cavitation_press_vhf_slope7d"] = _slope7_cycle(cav_pv)
        if z_vhf is not None and z_bt is not None:
            feat["phys__cavitation_vhf_minus_bt"] = (z_vhf - np.maximum(0.0, z_bt)).astype(np.float32)
        if press is not None and load is not None:
            feat["phys__pump_press_over_load"] = (press / np.maximum(load, 15.0)).astype(np.float32)

        # 8d) 7 Explicit Fault Physics Channels + V5 Global RUL & Onset-Age Boundary Clocks
        ch_list: list[np.ndarray] = []
        if z_bt is not None and z_vhf is not None:
            ch_b = (0.5 * z_bt + 0.5 * z_vhf).astype(np.float32)
            feat["ch__bearing"] = ch_b
            feat["ch__bearing_ewm7"] = _ewm_cycle(ch_b, 7)
            ch_list.append(ch_b)
        if z_v1x is not None and z_vib is not None:
            ch_i = (0.6 * z_v1x + 0.4 * z_vib).astype(np.float32)
            feat["ch__imbalance"] = ch_i
            feat["ch__imbalance_ewm7"] = _ewm_cycle(ch_i, 7)
            ch_list.append(ch_i)
        if z_v2x is not None and z_ct is not None:
            ch_m = (0.5 * z_v2x + 0.5 * z_ct).astype(np.float32)
            feat["ch__misalignment"] = ch_m
            feat["ch__misalignment_ewm7"] = _ewm_cycle(ch_m, 7)
            ch_list.append(ch_m)
        if z_wt is not None:
            ch_w = (z_wt - 0.5 * np.maximum(0.0, op_z_load) if op_z_load is not None else z_wt).astype(np.float32)
            feat["ch__winding"] = ch_w
            feat["ch__winding_ewm7"] = _ewm_cycle(ch_w, 7)
            ch_list.append(ch_w)
        if z_bt is not None and z_vib is not None:
            ch_l = (z_bt - 0.5 * np.maximum(0.0, z_vib) - (0.5 * np.maximum(0.0, op_z_load) if op_z_load is not None else 0.0)).astype(np.float32)
            feat["ch__lube"] = ch_l
            feat["ch__lube_ewm7"] = _ewm_cycle(ch_l, 7)
            ch_list.append(ch_l)
        if ov_comp is not None:
            feat["ch__overload"] = ov_comp
            feat["ch__overload_ewm7"] = _ewm_cycle(ov_comp, 7)
            ch_list.append(ov_comp)
        if z_vhf is not None and z_press is not None:
            ch_c = (0.55 * z_vhf - 0.45 * z_press).astype(np.float32)
            feat["ch__cavitation"] = ch_c
            feat["ch__cavitation_ewm7"] = _ewm_cycle(ch_c, 7)
            ch_list.append(ch_c)

        if ch_list:
            ch_mat = np.column_stack(ch_list)
            ch_sorted = np.sort(np.where(np.isfinite(ch_mat), ch_mat, -1e9), axis=1)
            top1 = np.where(ch_sorted[:, -1] > -1e8, ch_sorted[:, -1], np.nan).astype(np.float32)
            top2 = (
                np.where(ch_sorted[:, -2] > -1e8, ch_sorted[:, -2], 0.0).astype(np.float32)
                if ch_sorted.shape[1] >= 2
                else np.zeros(len(work), dtype=np.float32)
            )
            feat["ch__top1"] = top1
            feat["ch__top2"] = top2
            feat["ch__margin"] = (top1 - top2).astype(np.float32)
            feat["ch__top1_ewm7"] = _ewm_cycle(top1, 7)
            feat["ch__top1_slope7d"] = _slope7_cycle(top1)
            feat["ch__top1_cusum"] = _cusum_cycle(top1, k_thr=0.5)

        v5_z_parts = [res_sorted[c].to_numpy(dtype=np.float32) for c in z_cols] if z_cols else []
        if ov_comp is not None:
            v5_z_parts.append(ov_comp)
        if op_z_load is not None:
            v5_z_parts.append(op_z_load)
        if op_z_slip is not None:
            v5_z_parts.append(op_z_slip)
        if v5_z_parts:
            v5_mat = np.column_stack(v5_z_parts)
            with np.errstate(all="ignore"):
                zv5_max = np.nanmax(v5_mat, axis=1).astype(np.float32)
                zv5_l2 = np.sqrt(np.nansum(np.square(v5_mat), axis=1)).astype(np.float32)
            feat["global__z_max_v5"] = zv5_max
            feat["global__z_l2_v5"] = zv5_l2
            zv5_s = pd.Series(zv5_max)
            zv5_grp = zv5_s.groupby(ck, sort=False)
            zv5_ewm3 = zv5_grp.ewm(span=3, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float32)
            zv5_ewm14 = zv5_grp.ewm(span=14, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float32)
            zv5_slope7 = _slope7_cycle(zv5_max)
            feat["global__v5_ewm3_minus_14"] = (zv5_ewm3 - zv5_ewm14).astype(np.float32)
            feat["global__v5_slope7d"] = zv5_slope7
            feat["global__v5_cusum"] = _cusum_cycle(zv5_max, k_thr=0.5)
            # Physics RUL estimate (days to z=5.0 threshold) & 7d acceleration ratio
            feat["global__v5_est_rul_z5"] = np.clip(
                (5.0 - zv5_max) / np.maximum(np.nan_to_num(zv5_slope7, nan=0.0), 0.05), -5.0, 30.0
            ).astype(np.float32)
            lag7_zv5 = zv5_grp.shift(7).to_numpy(dtype=np.float32)
            feat["global__v5_ratio_now_vs_7d"] = (zv5_max / np.maximum(np.nan_to_num(lag7_zv5, nan=0.5), 0.5)).astype(np.float32)
            exc15 = pd.Series(np.maximum(0.0, np.nan_to_num(zv5_max, nan=0.0) - 1.5).astype(np.float32))
            feat["global__v5_cum_excess_15_21d"] = exc15.groupby(ck, sort=False).rolling(21, min_periods=1).sum().to_numpy(dtype=np.float32)
            # Strictly causal onset-age streaks (reset on calendar gap or drop below threshold)
            dates_d = work["__dt__"].to_numpy(dtype="datetime64[D]")
            for thr, tag in [(1.5, "15"), (2.5, "25"), (3.5, "35")]:
                onset = np.zeros(len(work), dtype=np.float32)
                for b0, b1 in zip(bounds[:-1], bounds[1:]):
                    run = 0
                    for pos in range(b0, b1):
                        consecutive = pos > b0 and dates_d[pos] - dates_d[pos - 1] == np.timedelta64(1, "D")
                        run = (run + 1 if consecutive else 1) if (np.isfinite(zv5_max[pos]) and zv5_max[pos] > thr) else 0
                        onset[pos] = run
                feat[f"global__v5_days_onset_{tag}"] = onset
