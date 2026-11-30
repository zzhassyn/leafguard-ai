"""Local inference pipeline: generates predictions.csv AND precomputed UI/Bot explainability bundle.

100% local execution (zero external API calls). Uses ONLY past train.csv rows strictly < test dates
as causal history for known assets.

Usage:
    python -m src.predict --data-dir data --out predictions.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.explain import build_fact_json, compute_shap_top_factors, render_deterministic_bilingual_explanation
from src.fault_specialist import refine_fault_families
from src.models_gbdt import apply_fault_mask
from src.postprocess import compute_causal_obs_days
from src.schema import ResolvedSchema, merge_assets
from src.utils import LOGGER, ensure_dir, save_json, setup_logging


def predict_dataframe(
    test_df: pd.DataFrame,
    bundle: dict[str, Any],
    history_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Run strictly causal inference on test_df, returning (pred_df, X_test, res_test, fault_probs_blend)."""
    schema = ResolvedSchema.from_dict(bundle["schema"])
    fe = bundle["feature_engine"]
    mask_map = bundle["mask_map"]
    gbdt = bundle["gbdt_models"]
    sota_models = bundle.get("sota_models")
    nn_model = bundle["nn_model"]
    postproc = bundle["postproc"]

    X_test, res_test = fe.transform(test_df, history_df=history_df)

    atype_col = schema.col("asset_type")
    test_atypes = test_df[atype_col].astype(str).to_numpy() if atype_col and atype_col in test_df else np.full(len(test_df), "all")

    r_preds = gbdt.predict_risk_by_family(X_test)
    f_cond = gbdt.predict_fault_cond_by_family(X_test)
    f_joint = gbdt.predict_fault_joint_cond_by_family(X_test)

    f_preds: dict[str, np.ndarray] = {}
    for fam, probs in f_cond.items():
        f_preds[f"{fam}_cond"] = apply_fault_mask(probs, test_atypes, mask_map)
    for fam, probs in f_joint.items():
        f_preds[fam] = apply_fault_mask(probs, test_atypes, mask_map)

    ovr_mat = gbdt.predict_ovr_fault_risks(X_test, test_atypes, mask_map) if hasattr(gbdt, "predict_ovr_fault_risks") else None
    if ovr_mat is not None:
        r_preds["ovr_max"] = np.clip(np.max(ovr_mat, axis=1), 1e-5, 1.0 - 1e-5)
        r_preds["ovr_union"] = np.clip(1.0 - np.prod(1.0 - ovr_mat, axis=1), 1e-5, 1.0 - 1e-5)
        ovr_norm = ovr_mat / np.clip(ovr_mat.sum(axis=1, keepdims=True), 1e-12, None)
        f_preds["ovr_specialist"] = apply_fault_mask(ovr_norm, test_atypes, mask_map)

    if sota_models is not None:
        if hasattr(sota_models, 'predict_risk_by_family'):
            r_preds.update(sota_models.predict_risk_by_family(X_test))
        else:
            rmlp_r = sota_models.predict_risk(X_test)
            if rmlp_r is not None:
                r_preds['realmlp_prox'] = rmlp_r
        for fam, probs in sota_models.predict_fault_by_family(X_test).items():
            f_preds[fam] = apply_fault_mask(probs, test_atypes, mask_map)

    if nn_model is not None:
        # Compute causal sequences using past train history if provided
        hist_X = None
        if history_df is not None and len(history_df) > 0:
            hist_X, _ = fe.transform(history_df, history_df=None)
        if hasattr(nn_model, 'predict_by_family'):
            for architecture, (nn_r, nn_f) in nn_model.predict_by_family(test_df, X_test, schema, history_df=history_df, history_X=hist_X).items():
                r_preds['nn_' + architecture] = nn_r
                f_preds['nn_' + architecture] = apply_fault_mask(nn_f, test_atypes, mask_map)
        else:
            nn_r, nn_f = nn_model.predict(test_df, X_test, schema, history_df=history_df, history_X=hist_X)
            r_preds['temporal_nn'] = nn_r
            f_preds['temporal_nn'] = apply_fault_mask(nn_f, test_atypes, mask_map)

    specialist = bundle.get('tri_fault_specialist')
    if specialist is not None:
        f_preds = refine_fault_families(f_preds, specialist, test_df, history_df, test_atypes, mask_map)
    obs_days = compute_causal_obs_days(test_df, schema.col("asset_id"), schema.col("date"), history_df=history_df)
    final_risk, final_faults, blended_fault_probs = postproc.transform(
        r_preds,
        f_preds,
        obs_days=obs_days,
        ovr_risks=ovr_mat,
        meta_df=test_df,
        aid_col=schema.col("asset_id"),
        date_col=schema.col("date"),
        dsr_col=schema.col("days_since_repair"),
    )
    row_id_col = schema.col("row_id")
    pred_df = pd.DataFrame(
        {
            "row_id": test_df[row_id_col].to_numpy() if row_id_col and row_id_col in test_df.columns else np.arange(1, len(test_df) + 1),
            "risk_7d": np.round(np.clip(final_risk, 0.0, 1.0), 6),
            "fault_type": final_faults,
        }
    )
    return pred_df, X_test, res_test, blended_fault_probs


def run_predict_pipeline(
    data_dir: str | Path,
    artifacts_dir: str | Path = "artifacts",
    predictions_out: str | Path = "predictions.csv",
    build_ui_cache: bool = True,
) -> Path:
    setup_logging()
    data_dir = Path(data_dir)
    art_dir = ensure_dir(artifacts_dir)

    bundle = joblib.load(art_dir / "model_bundle.joblib")
    cfg = bundle["cfg"]
    schema = ResolvedSchema.from_dict(bundle["schema"])

    assets_path = data_dir / "assets.csv"
    assets_df = pd.read_csv(assets_path) if assets_path.exists() else None
    train_path = data_dir / "train.csv"
    train_df = merge_assets(pd.read_csv(train_path), assets_df, cfg) if train_path.exists() else None
    test_df = merge_assets(pd.read_csv(data_dir / "test.csv"), assets_df, cfg)

    LOGGER.info("Running strictly causal local inference on %d test rows...", len(test_df))
    pred_df, X_test, res_test, blended_fprobs = predict_dataframe(test_df, bundle, history_df=train_df)

    out_path = Path(predictions_out)
    pred_df.to_csv(out_path, index=False)
    test_export = pred_df.copy()
    for j, label in enumerate(schema.fault_classes):
        test_export['p__' + label] = blended_fprobs[:, j]
    test_export.to_csv(art_dir / 'test_predictions.csv', index=False)
    LOGGER.info(
        "Wrote %s (%d rows) | risk mean=%.4f, max=%.4f | fault dist=%s",
        out_path,
        len(pred_df),
        pred_df["risk_7d"].mean(),
        pred_df["risk_7d"].max(),
        pred_df["fault_type"].value_counts().to_dict(),
    )

    if build_ui_cache:
        _save_ui_bundle(test_df, X_test, res_test, pred_df, blended_fprobs, bundle, schema, art_dir, train_df)

    return out_path


def _save_ui_bundle(
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    res_test: pd.DataFrame,
    pred_df: pd.DataFrame,
    blended_fprobs: np.ndarray,
    bundle: dict[str, Any],
    schema: ResolvedSchema,
    art_dir: Path,
    train_df: pd.DataFrame | None = None,
) -> None:
    """Save compact parquet & precomputed SHAP/Fact-JSON explanations for instant 10s dashboard UX."""
    cfg = bundle["cfg"]
    ui_med_thr = float(cfg.get("ui", {}).get("risk_medium_threshold", 0.30))
    aid_col = schema.col("asset_id")
    date_col = schema.col("date")
    atype_col = schema.col("asset_type")
    ws_col = schema.col("workshop")
    dsr_col = schema.col("days_since_repair")

    ui_df = pd.DataFrame(
        {
            "row_id": pred_df["row_id"].to_numpy(),
            "asset_id": test_df[aid_col].astype(str).to_numpy(),
            "asset_type": test_df[atype_col].astype(str).to_numpy() if atype_col and atype_col in test_df else "equipment",
            "workshop": test_df[ws_col].astype(str).to_numpy() if ws_col and ws_col in test_df.columns else "—",
            "date": pd.to_datetime(test_df[date_col]).dt.strftime("%Y-%m-%d").to_numpy(),
            "risk_7d": pred_df["risk_7d"].to_numpy(dtype=np.float32),
            "raw_fault_type": pred_df["fault_type"].astype(str).to_numpy(),
        }
    )
    # Human-friendly display fault: show healthy when risk < ui_med_thr, else top fault class!
    top_fault_cls = np.array([schema.fault_classes[i] for i in np.argmax(blended_fprobs, axis=1)], dtype=object)
    ui_df["display_fault_type"] = np.where(ui_df["risk_7d"] >= ui_med_thr, top_fault_cls, schema.healthy_label)

    extra_columns = {
        f"prob__{class_name}": blended_fprobs[:, class_index].astype(np.float32)
        for class_index, class_name in enumerate(schema.fault_classes)
    }

    # Keep raw sensors, context, counterfactual norms, z-scores & 7d trends for plotting and explanations
    keep_raw = [c for c in [dsr_col] + schema.context_cols + schema.primary_sensor_cols if c and c in test_df.columns]
    for c in keep_raw:
        extra_columns[c] = pd.to_numeric(test_df[c], errors="coerce").to_numpy(dtype=np.float32)
    for c in res_test.columns:
        extra_columns[c] = res_test[c].to_numpy(dtype=np.float32)
    for s in schema.primary_sensor_cols:
        for suf in ("delta_7d", "std_7d", "slope_7d"):
            k = f"res_{s}__{suf}"
            if k in X_test.columns:
                extra_columns[k] = X_test[k].to_numpy(dtype=np.float32)

    ui_df = pd.concat([ui_df, pd.DataFrame(extra_columns, index=ui_df.index)], axis=1)

    ui_df.to_parquet(art_dir / "ui_bundle.parquet", index=False)

    # Also save last 30 days of train_df with counterfactual expectations so charts on early test days have context!
    if train_df is not None and len(train_df) > 0:
        tr_dates = pd.to_datetime(train_df[date_col])
        cutoff = tr_dates.max() - pd.Timedelta(days=30)
        hist_tail = train_df.loc[tr_dates >= cutoff].copy().reset_index(drop=True)
        if len(hist_tail) > 0:
            fe = bundle["feature_engine"]
            res_tail = fe.residual_model.transform(hist_tail)
            hist_ui = pd.DataFrame(
                {
                    "asset_id": hist_tail[aid_col].astype(str).to_numpy(),
                    "date": pd.to_datetime(hist_tail[date_col]).dt.strftime("%Y-%m-%d").to_numpy(),
                }
            )
            history_columns = {
                column: pd.to_numeric(hist_tail[column], errors="coerce").to_numpy(dtype=np.float32)
                for column in keep_raw if column in hist_tail.columns
            }
            history_columns.update({column: res_tail[column].to_numpy(dtype=np.float32) for column in res_tail.columns})
            hist_ui = pd.concat([hist_ui, pd.DataFrame(history_columns, index=hist_ui.index)], axis=1)
            hist_ui.to_parquet(art_dir / "ui_history_tail.parquet", index=False)

    # Precompute SHAP factors for the Top-12 highest-risk rows of each date (fast & crisp!)
    lgbm_list = bundle["gbdt_models"].risk_models.get("lgbm", [])
    shap_map: dict[str, list[dict[str, Any]]] = {}
    if lgbm_list:
        top_indices = (
            ui_df.assign(__pos__=np.arange(len(ui_df)))
            .sort_values(["date", "risk_7d"], ascending=[True, False])
            .groupby("date")
            .head(12)["__pos__"]
            .to_numpy()
        )
        shap_rows = compute_shap_top_factors(lgbm_list[0], X_test.iloc[top_indices], top_k=5)
        for pos, factors in zip(top_indices, shap_rows):
            key = f"{ui_df.iloc[pos]['asset_id']}|{ui_df.iloc[pos]['date']}"
            shap_map[key] = factors

    save_json(shap_map, art_dir / "ui_shap_top.json")
    save_json(schema.to_dict(), art_dir / "ui_schema.json")
    LOGGER.info("Saved UI cache (%d rows, %d precomputed SHAP cards) to %s", len(ui_df), len(shap_map), art_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--out", default="predictions.csv")
    parser.add_argument("--no-ui-cache", action="store_true")
    args = parser.parse_args()
    run_predict_pipeline(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        predictions_out=args.out,
        build_ui_cache=not args.no_ui_cache,
    )
