"""Healthy Counterfactual Baseline Regressor.

Learns expected normal sensor values as a function of operating context
(asset_type, nominal_power, age, load_pct, rpm, ambient_temp, starts, seasonality)
STRICTLY on healthy training rows, producing physically grounded residuals:
    residual = actual - expected_norm(load, ambient_temp, asset_type, ...)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from src.schema import ResolvedSchema


@dataclass
class CounterfactualResidualModel:
    schema: ResolvedSchema
    sensor_cols: list[str] = field(default_factory=list)
    context_feature_names: list[str] = field(default_factory=list)
    asset_type_categories: list[str] = field(default_factory=list)
    models: dict[str, HistGradientBoostingRegressor] = field(default_factory=dict)
    type_residual_std: dict[str, dict[str, float]] = field(default_factory=dict)
    global_residual_std: dict[str, float] = field(default_factory=dict)
    # V5: unconditioned (ambient + static specs only, NO load/rpm conditioning!) norms
    # so overload (elevated load_pct + RPM drop + thermal rise) is never cancelled out!
    regime_sensor_cols: list[str] = field(default_factory=list)
    static_context_feature_names: list[str] = field(default_factory=list)
    regime_models: dict[str, HistGradientBoostingRegressor] = field(default_factory=dict)
    regime_type_std: dict[str, dict[str, float]] = field(default_factory=dict)
    regime_global_std: dict[str, float] = field(default_factory=dict)

    def _build_static_context_matrix(self, df: pd.DataFrame, fit_categories: bool = False) -> pd.DataFrame:
        """Ambient + static asset specs only (strictly excludes load_pct, rpm, starts, operating_hours)."""
        out = pd.DataFrame(index=df.index)
        atype_col = self.schema.col("asset_type")
        if atype_col and atype_col in df.columns:
            vals = df[atype_col].astype(str)
            cat_map = {c: i for i, c in enumerate(self.asset_type_categories)}
            out["sctx_asset_type"] = vals.map(cat_map).fillna(-1).astype(float)

        date_col = self.schema.col("date")
        if date_col and date_col in df.columns:
            dt = pd.to_datetime(df[date_col])
            comm_col = self.schema.col("commission_date")
            if comm_col and comm_col in df.columns:
                comm_dt = pd.to_datetime(df[comm_col], errors="coerce")
                out["sctx_age_years"] = (dt - comm_dt).dt.days / 365.25

        for role in ("ambient_temp", "nominal_power", "nominal_current", "nominal_rpm"):
            col = self.schema.col(role)
            if col and col in df.columns:
                out[f"sctx_{col}"] = pd.to_numeric(df[col], errors="coerce").astype(float)

        if fit_categories:
            if out.shape[1] == 0:
                out["sctx_constant"] = 1.0
            self.static_context_feature_names = list(out.columns)
        else:
            if "sctx_constant" in self.static_context_feature_names:
                out["sctx_constant"] = 1.0
            for c in self.static_context_feature_names:
                if c not in out.columns:
                    out[c] = np.nan
            out = out[self.static_context_feature_names]
        return out

    def _build_context_matrix(self, df: pd.DataFrame, fit_categories: bool = False) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        atype_col = self.schema.col("asset_type")
        if atype_col and atype_col in df.columns:
            vals = df[atype_col].astype(str)
            if fit_categories:
                self.asset_type_categories = sorted(vals.unique().tolist())
            cat_map = {c: i for i, c in enumerate(self.asset_type_categories)}
            out["ctx_asset_type"] = vals.map(cat_map).fillna(-1).astype(float)

        date_col = self.schema.col("date")
        if date_col and date_col in df.columns:
            dt = pd.to_datetime(df[date_col])
            comm_col = self.schema.col("commission_date")
            if comm_col and comm_col in df.columns:
                comm_dt = pd.to_datetime(df[comm_col], errors="coerce")
                age_yrs = (dt - comm_dt).dt.days / 365.25
                out["ctx_age_years"] = age_yrs

        for col in self.schema.context_cols:
            if col in df.columns:
                out[f"ctx_{col}"] = pd.to_numeric(df[col], errors="coerce").astype(float)

        if fit_categories:
            if out.shape[1] == 0:
                out["ctx_constant"] = 1.0
            self.context_feature_names = list(out.columns)
        else:
            if "ctx_constant" in self.context_feature_names:
                out["ctx_constant"] = 1.0
            for c in self.context_feature_names:
                if c not in out.columns:
                    out[c] = np.nan
            out = out[self.context_feature_names]
        return out

    def fit_transform_train(self, train_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
        """Fit strictly on healthy rows of train_df.

        Uses internal GroupKFold by asset_id to compute unbiased OOF residuals on train_df
        (prevents training residuals from looking artificially tighter than test residuals!),
        then refits final regressors on all healthy train rows for transforming val/test.
        With insufficient groups or healthy rows per split, expectations fall back to
        the final regressor and are in-sample rather than unbiased OOF estimates.
        """
        self.models.clear()
        self.type_residual_std.clear()
        self.global_residual_std.clear()
        self.asset_type_categories = []
        self.context_feature_names = []
        self.regime_models.clear()
        self.regime_type_std.clear()
        self.regime_global_std.clear()
        self.regime_sensor_cols = []
        self.static_context_feature_names = []
        target_col = self.schema.col("target")
        aid_col = self.schema.col("asset_id")
        atype_col = self.schema.col("asset_type")

        self.sensor_cols = [c for c in self.schema.primary_sensor_cols if c in train_df.columns]
        ctx_all = self._build_context_matrix(train_df, fit_categories=True)

        healthy_mask = (train_df[target_col].astype(str) == self.schema.healthy_label).to_numpy()
        groups = train_df[aid_col].astype(str).to_numpy()
        n_splits = min(3, len(np.unique(groups)))

        res_frame = pd.DataFrame(index=train_df.index)
        atypes = train_df[atype_col].astype(str) if atype_col and atype_col in train_df.columns else pd.Series("all", index=train_df.index)

        for sensor in self.sensor_cols:
            y = pd.to_numeric(train_df[sensor], errors="coerce").to_numpy(dtype=float)
            valid_healthy = healthy_mask & np.isfinite(y)
            if valid_healthy.sum() < 50:
                continue

            # 1. Unbiased OOF expectation for train_df
            oof_expected = np.full(len(train_df), np.nan, dtype=float)
            splits = GroupKFold(n_splits=n_splits).split(ctx_all, groups=groups) if n_splits >= 2 else ()
            # Split all rows by asset_id, fit only on healthy rows inside each train split
            for tr_i, va_i in splits:
                tr_h = tr_i[valid_healthy[tr_i]]
                if len(tr_h) < 30:
                    continue
                reg = self._make_regressor(seed)
                reg.fit(ctx_all.iloc[tr_h], y[tr_h])
                oof_expected[va_i] = reg.predict(ctx_all.iloc[va_i])

            # 2. Final regressor on ALL valid healthy train rows (used for val/test transform)
            final_reg = self._make_regressor(seed)
            final_reg.fit(ctx_all.iloc[valid_healthy], y[valid_healthy])
            self.models[sensor] = final_reg

            missing_oof = np.isnan(oof_expected)
            if missing_oof.any():
                oof_expected[missing_oof] = final_reg.predict(ctx_all.iloc[missing_oof])

            residual = y - oof_expected

            # Estimate healthy residual std per asset_type strictly from healthy train OOF residuals
            healthy_res = pd.Series(residual[valid_healthy], index=train_df.index[valid_healthy])
            healthy_types = atypes.iloc[valid_healthy]
            g_std = float(np.nanstd(healthy_res.to_numpy()))
            g_std = g_std if np.isfinite(g_std) and g_std > 1e-6 else 1.0
            self.global_residual_std[sensor] = g_std

            t_stds: dict[str, float] = {}
            for t_name, grp in healthy_res.groupby(healthy_types):
                s = float(np.nanstd(grp.to_numpy()))
                t_stds[str(t_name)] = s if (len(grp) >= 20 and np.isfinite(s) and s > 1e-6) else g_std
            self.type_residual_std[sensor] = t_stds

            denom = atypes.map(t_stds).fillna(g_std).to_numpy(dtype=float)
            res_frame[f"exp__{sensor}"] = oof_expected.astype(np.float32)
            res_frame[f"res__{sensor}"] = residual.astype(np.float32)
            res_frame[f"z__{sensor}"] = (residual / denom).astype(np.float32)

        # V5: Fit unconditioned (static + ambient-only) norms for load, rpm, current, temps
        # so overload deviations are never cancelled by load conditioning.
        sctx_all = self._build_static_context_matrix(train_df, fit_categories=True)
        regime_roles = ("load_pct", "rpm", "current", "bearing_temp_mean", "winding_temp_mean")
        self.regime_sensor_cols = []
        for role in regime_roles:
            col = self.schema.col(role)
            if col and col in train_df.columns and col not in self.regime_sensor_cols:
                self.regime_sensor_cols.append(col)

        for sensor in self.regime_sensor_cols:
            y = pd.to_numeric(train_df[sensor], errors="coerce").to_numpy(dtype=float)
            valid_healthy = healthy_mask & np.isfinite(y)
            if valid_healthy.sum() < 50:
                continue
            oof_expected = np.full(len(train_df), np.nan, dtype=float)
            splits = GroupKFold(n_splits=n_splits).split(sctx_all, groups=groups) if n_splits >= 2 else ()
            for tr_i, va_i in splits:
                tr_h = tr_i[valid_healthy[tr_i]]
                if len(tr_h) < 30:
                    continue
                reg = self._make_regressor(seed)
                reg.fit(sctx_all.iloc[tr_h], y[tr_h])
                oof_expected[va_i] = reg.predict(sctx_all.iloc[va_i])
            final_reg = self._make_regressor(seed)
            final_reg.fit(sctx_all.iloc[valid_healthy], y[valid_healthy])
            self.regime_models[sensor] = final_reg
            missing_oof = np.isnan(oof_expected)
            if missing_oof.any():
                oof_expected[missing_oof] = final_reg.predict(sctx_all.iloc[missing_oof])
            residual = y - oof_expected
            healthy_res = pd.Series(residual[valid_healthy], index=train_df.index[valid_healthy])
            healthy_types = atypes.iloc[valid_healthy]
            g_std = float(np.nanstd(healthy_res.to_numpy()))
            g_std = g_std if np.isfinite(g_std) and g_std > 1e-6 else 1.0
            self.regime_global_std[sensor] = g_std
            t_stds = {}
            for t_name, grp in healthy_res.groupby(healthy_types):
                s = float(np.nanstd(grp.to_numpy()))
                t_stds[str(t_name)] = s if (len(grp) >= 20 and np.isfinite(s) and s > 1e-6) else g_std
            self.regime_type_std[sensor] = t_stds
            denom = atypes.map(t_stds).fillna(g_std).to_numpy(dtype=float)
            res_frame[f"op_res__{sensor}"] = residual.astype(np.float32)
            res_frame[f"op_z__{sensor}"] = (residual / denom).astype(np.float32)

        return res_frame

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform validation or test data strictly using models fitted on train."""
        atype_col = self.schema.col("asset_type")
        atypes = df[atype_col].astype(str) if atype_col and atype_col in df.columns else pd.Series("all", index=df.index)
        ctx = self._build_context_matrix(df, fit_categories=False)
        res_frame = pd.DataFrame(index=df.index)

        for sensor, reg in self.models.items():
            if sensor not in df.columns:
                continue
            y = pd.to_numeric(df[sensor], errors="coerce").to_numpy(dtype=float)
            expected = reg.predict(ctx) if len(df) else np.empty(0, dtype=float)
            residual = y - expected
            t_stds = self.type_residual_std[sensor]
            g_std = self.global_residual_std[sensor]
            denom = atypes.map(t_stds).fillna(g_std).to_numpy(dtype=float)

            res_frame[f"exp__{sensor}"] = expected.astype(np.float32)
            res_frame[f"res__{sensor}"] = residual.astype(np.float32)
            res_frame[f"z__{sensor}"] = (residual / denom).astype(np.float32)

        regime_models = getattr(self, "regime_models", None)
        if regime_models:
            sctx = self._build_static_context_matrix(df, fit_categories=False)
            for sensor, reg in regime_models.items():
                if sensor not in df.columns:
                    continue
                y = pd.to_numeric(df[sensor], errors="coerce").to_numpy(dtype=float)
                expected = reg.predict(sctx) if len(df) else np.empty(0, dtype=float)
                residual = y - expected
                t_stds = self.regime_type_std[sensor]
                g_std = self.regime_global_std[sensor]
                denom = atypes.map(t_stds).fillna(g_std).to_numpy(dtype=float)
                res_frame[f"op_res__{sensor}"] = residual.astype(np.float32)
                res_frame[f"op_z__{sensor}"] = (residual / denom).astype(np.float32)

        return res_frame

    @staticmethod
    def _make_regressor(seed: int) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=70,
            max_depth=4,
            max_bins=128,
            learning_rate=0.07,
            min_samples_leaf=40,
            l2_regularization=2.0,
            random_state=seed,
        )
