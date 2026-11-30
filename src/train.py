"""End-to-end reproducible training pipeline: CV validation + Full Model Fit + Artifact Export.

Usage:
    python -m src.train --data-dir data --config configs/ml_config.yaml
    python -m src.train --data-dir data_synth --config configs/ml_config.yaml --fast
"""
from __future__ import annotations

import argparse
import copy
import gc
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.error_analysis import analyze_oof
from src.fault_specialist import TriFaultSpecialist, refine_fault_families
from src.features import CausalFeatureEngine
from src.models_gbdt import apply_fault_mask, compute_asset_type_fault_mask, fit_gbdt_fold
from src.models_nn import TORCH_AVAILABLE, fit_temporal_nn_fold
from src.models_sota import fit_sota_tabular_fold
from src.postprocess import EnsemblePostProcessor, compute_causal_obs_days
from src.schema import merge_assets, resolve_schema
from src.utils import LOGGER, ensure_dir, load_config, save_json, seed_everything, setup_logging
from src.validation import evaluate_predictions, make_temporal_unseen_folds
from src.v7_physics import TransferTriFault


def _fit_fault_specialist(rows, labels, schema, cfg, seed):
    if not cfg.get('models', {}).get('use_tri_fault_specialist', True):
        return None
    if cfg.get('models', {}).get('tri_fault_mode') == 'v7_transfer':
        if {'winding_overheat', 'lubrication_loss', 'overload'}.issubset(schema.fault_classes):
            return TransferTriFault.fit(rows, schema, labels, seed=seed)
        return None
    return TriFaultSpecialist.fit(rows, labels, schema, cfg, seed)


def _release_memory() -> None:
    """Free CPU and CUDA caches between heavy model families and folds."""
    gc.collect()
    if TORCH_AVAILABLE:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def nested_tuned_fold_config(training: pd.DataFrame, schema, base_cfg: dict, out_dir: Path, fold_id: int) -> dict:
    """Select parameters with inner CV solely inside this outer training fold.

    A global Optuna winner is useful for production, but must not be reused to
    score the same outer folds that selected it.
    """
    from src.tune_optuna import prepare_folds, run_studies, select_best_parameters
    cfg = copy.deepcopy(base_cfg)
    tuning = cfg.get('tuning', {})
    prepared = prepare_folds(training, schema, cfg)
    enabled = [family for family, key in [('lgbm', 'use_lgbm'), ('catboost', 'use_catboost'), ('xgb', 'use_xgb')]
               if cfg.get('models', {}).get(key, True)]
    result = run_studies(prepared, schema, cfg, families=enabled,
                         n_trials=int(tuning.get('nested_n_trials', 10)),
                         max_rounds=int(tuning.get('max_rounds', 300)), threads=int(tuning.get('threads', 4)))
    selected, _ = select_best_parameters(result)
    cfg.setdefault('models', {}).update(selected)
    result['models'] = selected
    save_json(result, out_dir / 'nested_tuning' / f'outer_fold_{fold_id}.json')
    return cfg


def train_pipeline(
    data_dir: str | Path,
    cfg_path: str | Path = "configs/ml_config.yaml",
    artifacts_dir: str | Path | None = None,
    fast: bool = False,
    optuna_best_path: str | Path | None = None,
) -> dict[str, Any]:
    setup_logging()
    cfg = load_config(cfg_path, best_params_path=optuna_best_path)
    cv_base_cfg = load_config(cfg_path, apply_tuning_overlay=False)
    tuned = bool(cfg.get('tuning', {}).get('loaded_best_params_path'))
    if fast:
        cfg["models"]["gbdt_seeds"] = [42]
        cfg["models"]["nn_epochs"] = 6
        cfg["models"]["realmlp_epochs"] = 8
        cfg['models']['realmlp_seeds'] = [42]
        cfg['models']['nn_seeds'] = [42]
        cfg['models']['nn_architectures'] = ['tcn_gru_attention']
        cfg['models']['tri_fast'] = True
        cfg["validation"]["n_temporal_folds"] = 3
        cv_base_cfg = copy.deepcopy(cfg)
        if tuned:
            for key in ('lgbm_params', 'catboost_params', 'xgb_params'):
                cv_base_cfg['models'][key] = load_config(cfg_path, apply_tuning_overlay=False).get('models', {}).get(key, {})
            cv_base_cfg.setdefault('tuning', {})['nested_n_trials'] = 1

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    data_dir = Path(data_dir)
    out_dir = ensure_dir(artifacts_dir or cfg["paths"]["artifacts_dir"])

    LOGGER.info("Loading training data from %s ...", data_dir)
    train_raw = pd.read_csv(data_dir / "train.csv")
    assets_path = data_dir / "assets.csv"
    assets_df = pd.read_csv(assets_path) if assets_path.exists() else None
    train_df = merge_assets(train_raw, assets_df, cfg)

    schema = resolve_schema(train_df, cfg)
    target_col = schema.col("target")
    atype_col = schema.col("asset_type")
    y_all_str = train_df[target_col].astype(str).to_numpy()
    atypes_all = train_df[atype_col].astype(str).to_numpy() if atype_col else np.full(len(train_df), "all")

    LOGGER.info(
        "Dataset: %d rows | %d fault classes: %s | fault_rate=%.2f%%",
        len(train_df),
        len(schema.fault_classes),
        schema.fault_classes,
        (y_all_str != schema.healthy_label).mean() * 100.0,
    )

    # 1. Dual-axis temporal + unseen-asset CV
    val_cfg = cfg.get("validation", {})
    folds = make_temporal_unseen_folds(
        train_df,
        schema,
        n_folds=int(val_cfg.get("n_temporal_folds", 4)),
        embargo_days=int(val_cfg.get("embargo_days", 7)),
        unseen_fraction=float(val_cfg.get("unseen_asset_fraction", 0.20)),
        seed=seed,
    )
    LOGGER.info("Built %d strictly-causal temporal+unseen folds (embargo=%dd)", len(folds), val_cfg.get("embargo_days", 7))
    if len(folds) < 2:
        raise ValueError('Training needs at least two temporal folds for honest meta cross-fitting.')

    oof_indices: list[np.ndarray] = []
    oof_unseen_flags: list[np.ndarray] = []
    oof_obs_days: list[np.ndarray] = []
    oof_fold_ids: list[np.ndarray] = []
    oof_ovr_list: list[np.ndarray] = []
    oof_risk_by_fam: dict[str, list[np.ndarray]] = {}
    oof_fault_by_fam: dict[str, list[np.ndarray]] = {}
    fold_logs: list[dict[str, Any]] = []

    for fold in folds:
        LOGGER.info(
            "--- Fold %d: train<=%s (%d rows) | val=%s..%s (%d rows, %.1f%% unseen) ---",
            fold.fold_id,
            fold.train_end_date.date(),
            len(fold.train_idx),
            fold.val_start_date.date(),
            fold.val_end_date.date(),
            len(fold.val_idx),
            fold.val_is_unseen.mean() * 100.0,
        )
        tr_df = train_df.iloc[fold.train_idx].reset_index(drop=True)
        va_df = train_df.iloc[fold.val_idx].reset_index(drop=True)
        y_tr = y_all_str[fold.train_idx]
        y_va = y_all_str[fold.val_idx]
        va_atypes = atypes_all[fold.val_idx]
        fold_cfg = nested_tuned_fold_config(tr_df, schema, cv_base_cfg, out_dir, fold.fold_id) if tuned else cfg

        # Fit feature engine STRICTLY on tr_df; transform va_df using tr_df strictly as past history!
        fe = CausalFeatureEngine(schema=schema, cfg=cfg)
        X_tr, _ = fe.fit_transform(tr_df, seed=seed + fold.fold_id)
        X_va, _ = fe.transform(va_df, history_df=tr_df)

        mask_map = compute_asset_type_fault_mask(tr_df, schema)
        gbdt_models = fit_gbdt_fold(X_tr, y_tr, X_va, y_va, schema, fold_cfg, train_df_meta=tr_df)

        r_preds = gbdt_models.predict_risk_by_family(X_va)
        f_cond = gbdt_models.predict_fault_cond_by_family(X_va)
        f_joint = gbdt_models.predict_fault_joint_cond_by_family(X_va)

        f_preds: dict[str, np.ndarray] = {}
        for fam, probs in f_cond.items():
            f_preds[f"{fam}_cond"] = apply_fault_mask(probs, va_atypes, mask_map)
        for fam, probs in f_joint.items():
            f_preds[fam] = apply_fault_mask(probs, va_atypes, mask_map)

        # Per-Fault One-vs-Rest Specialist Heads (boosts quiet faults: overload, lubrication_loss, cavitation!)
        ovr_mat = gbdt_models.predict_ovr_fault_risks(X_va, va_atypes, mask_map)
        if ovr_mat is not None:
            r_preds["ovr_max"] = np.clip(np.max(ovr_mat, axis=1), 1e-5, 1.0 - 1e-5)
            r_preds["ovr_union"] = np.clip(1.0 - np.prod(1.0 - ovr_mat, axis=1), 1e-5, 1.0 - 1e-5)
            ovr_norm = ovr_mat / np.clip(ovr_mat.sum(axis=1, keepdims=True), 1e-12, None)
            f_preds["ovr_specialist"] = apply_fault_mask(ovr_norm, va_atypes, mask_map)
            oof_ovr_list.append(ovr_mat)
        del gbdt_models
        _release_memory()

        # Kaggle/GitHub SOTA Tabular Neural Network (pytabkit RealMLP-TD + TabICL on GPU)
        sota_models = fit_sota_tabular_fold(tr_df, X_tr, y_tr, schema, cfg, seed=seed + fold.fold_id)
        if sota_models is not None:
            if hasattr(sota_models, 'predict_risk_by_family'):
                r_preds.update(sota_models.predict_risk_by_family(X_va))
            else:
                rmlp_r = sota_models.predict_risk(X_va)
                if rmlp_r is not None:
                    r_preds['realmlp_prox'] = rmlp_r
            for fam, probs in sota_models.predict_fault_by_family(X_va).items():
                f_preds[fam] = apply_fault_mask(probs, va_atypes, mask_map)
        del sota_models
        _release_memory()

        # Optional PyTorch Causal Temporal NN
        if TORCH_AVAILABLE and cfg.get("models", {}).get("use_temporal_nn", True):
            nn_model = fit_temporal_nn_fold(
                tr_df, X_tr, y_tr, va_df, X_va, y_va, schema, cfg, seed=seed + fold.fold_id
            )
            if nn_model is not None:
                if hasattr(nn_model, 'predict_by_family'):
                    for architecture, (nn_r, nn_f) in nn_model.predict_by_family(va_df, X_va, schema, history_df=tr_df, history_X=X_tr).items():
                        r_preds['nn_' + architecture] = nn_r
                        f_preds['nn_' + architecture] = apply_fault_mask(nn_f, va_atypes, mask_map)
                else:
                    nn_r, nn_f = nn_model.predict(va_df, X_va, schema, history_df=tr_df, history_X=X_tr)
                    r_preds['temporal_nn'] = nn_r
                    f_preds['temporal_nn'] = apply_fault_mask(nn_f, va_atypes, mask_map)
            del nn_model
            _release_memory()

        if fold_cfg.get('models', {}).get('use_tri_fault_specialist', True):
            specialist = _fit_fault_specialist(tr_df, y_tr, schema, fold_cfg, seed + fold.fold_id)
            if specialist is not None:
                f_preds = refine_fault_families(f_preds, specialist, va_df, tr_df, va_atypes, mask_map)
            del specialist
            _release_memory()

        oof_indices.append(fold.val_idx)
        oof_unseen_flags.append(fold.val_is_unseen)
        oof_fold_ids.append(np.full(len(fold.val_idx), fold.fold_id, dtype=int))
        oof_obs_days.append(
            compute_causal_obs_days(va_df, schema.col("asset_id"), schema.col("date"), history_df=tr_df)
        )
        for fam, p in r_preds.items():
            oof_risk_by_fam.setdefault(fam, []).append(p)
        for fam, p in f_preds.items():
            oof_fault_by_fam.setdefault(fam, []).append(p)

        # Quick fold log (simple average)
        mean_r = np.mean(list(r_preds.values()), axis=0)
        mean_f_p = np.mean(list(f_preds.values()), axis=0)
        mean_f_c = np.array([schema.fault_classes[i] for i in np.argmax(mean_f_p, axis=1)], dtype=object)
        f_metrics = evaluate_predictions(
            y_va,
            mean_r,
            mean_f_c,
            schema.fault_classes,
            schema.healthy_label,
            macro_f1_mode=val_cfg.get("macro_f1_mode", "fault_only"),
            unseen_mask=fold.val_is_unseen,
        )
        fold_logs.append({"fold": fold.fold_id, **f_metrics})
        LOGGER.info(
            "Fold %d quick blend | AP=%.4f (known=%.4f, unseen=%.4f) | macro-F1=%.4f",
            fold.fold_id,
            f_metrics["ap"],
            f_metrics.get("ap_known", 0.0),
            f_metrics.get("ap_unseen", 0.0),
            f_metrics["macro_f1"],
        )

    # 2. Aggregate OOF predictions & fit Ensemble Post-Processor (+ Nested L2 Causal Meta-Stacker)
    all_oof_idx = np.concatenate(oof_indices)
    all_oof_unseen = np.concatenate(oof_unseen_flags)
    all_oof_obs_days = np.concatenate(oof_obs_days)
    all_oof_fold_ids = np.concatenate(oof_fold_ids)
    all_oof_ovr = np.vstack(oof_ovr_list) if len(oof_ovr_list) == len(oof_indices) else None
    y_oof_str = y_all_str[all_oof_idx]
    meta_oof = train_df.iloc[all_oof_idx].reset_index(drop=True)

    # Keep only families present in ALL folds cleanly
    n_f_done = len(oof_indices)
    oof_r_concat = {fam: np.concatenate(arrs) for fam, arrs in oof_risk_by_fam.items() if len(arrs) == n_f_done}
    oof_f_concat = {fam: np.concatenate(arrs) for fam, arrs in oof_fault_by_fam.items() if len(arrs) == n_f_done}

    # Log single-family AP & macro-F1 for ablation table in README!
    family_metrics: dict[str, Any] = {}
    for fam, p in oof_r_concat.items():
        m = evaluate_predictions(
            y_oof_str,
            p,
            np.full(len(y_oof_str), schema.healthy_label, dtype=object),
            schema.fault_classes,
            schema.healthy_label,
            unseen_mask=all_oof_unseen,
        )
        family_metrics[f"risk_{fam}"] = {
            "ap": round(m["ap"], 5),
            "ap_known": round(m.get("ap_known", 0.0), 5),
            "ap_unseen": round(m.get("ap_unseen", 0.0), 5),
        }

    postproc = EnsemblePostProcessor(
        fault_classes=schema.fault_classes,
        healthy_label=schema.healthy_label,
        macro_f1_mode=val_cfg.get("macro_f1_mode", "fault_only"),
        weight_trials=int(cfg.get('postprocess', {}).get('weight_trials', 64)),
        optimizer_maxiter=int(cfg.get('postprocess', {}).get('optimizer_maxiter', 160)),
    )
    oof_final_risk, oof_final_faults = postproc.fit(
        y_oof_str,
        oof_r_concat,
        oof_f_concat,
        calibrate_risk=bool(cfg.get("models", {}).get("calibrate_risk", True)),
        obs_days_oof=all_oof_obs_days,
        ovr_risks_oof=all_oof_ovr,
        meta_oof=meta_oof,
        fold_ids_oof=all_oof_fold_ids,
        aid_col=schema.col("asset_id"),
        date_col=schema.col("date"),
        dsr_col=schema.col("days_since_repair"),
        use_l2_stacker=bool(cfg.get("models", {}).get("use_l2_temporal_stacker", True)),
    )
    LOGGER.info(
        "Adaptive cold-start snap alpha: %.3f | L2 causal temporal stacker weight: %.3f",
        postproc.cold_snap_alpha,
        postproc.l2_blend_weight,
    )
    oof_metrics = evaluate_predictions(
        y_oof_str,
        oof_final_risk,
        oof_final_faults,
        schema.fault_classes,
        schema.healthy_label,
        macro_f1_mode=val_cfg.get("macro_f1_mode", "fault_only"),
        unseen_mask=all_oof_unseen,
    )
    LOGGER.info(
        "=== OOF ENSEMBLE | AP=%.5f (known=%.5f, unseen=%.5f) | macro-F1=%.5f (fault_only=%.5f, all=%.5f) ===",
        oof_metrics["ap"],
        oof_metrics.get("ap_known", 0.0),
        oof_metrics.get("ap_unseen", 0.0),
        oof_metrics["macro_f1"],
        oof_metrics["macro_f1_fault_only"],
        oof_metrics["macro_f1_all_rows"],
    )
    LOGGER.info("Risk blend weights: %s", postproc.risk_weights)
    LOGGER.info("Fault blend weights: %s", postproc.fault_weights)

    row_id_col = schema.col("row_id")
    oof_frame = pd.DataFrame(
        {
            "row_id": train_df.iloc[all_oof_idx][row_id_col].to_numpy() if row_id_col else all_oof_idx,
            "fold": np.concatenate([np.full(len(fold.val_idx), fold.fold_id) for fold in folds]),
            "is_unseen": all_oof_unseen,
            "y_true": y_oof_str,
            "risk_7d": oof_final_risk,
            "fault_type": oof_final_faults,
        }
    )
    for j, cname in enumerate(schema.fault_classes):
        oof_frame['p__' + cname] = postproc.oof_fault_probs_[:, j]
    oof_frame.to_csv(out_dir / "oof_predictions.csv", index=False)
    np.savez_compressed(out_dir / 'oof_family_predictions.npz',
                        **{'risk__' + k: v for k, v in oof_r_concat.items()},
                        **{'fault__' + k: v for k, v in oof_f_concat.items()})
    save_json({'postprocessing': 'leave_one_fold_out_all_choices',
               'crossfit_audit': postproc.crossfit_audit_,
               'validation': val_cfg, 'seed': seed,
               'fault_classes': schema.fault_classes,
               'risk_families': list(oof_r_concat), 'fault_families': list(oof_f_concat),
               'hyperparameter_selection': 'nested_within_outer_training' if tuned else 'fixed_configuration',
               'optuna_best_path': str(optuna_best_path) if optuna_best_path else None},
              out_dir / 'oof_provenance.json')
    error_analysis = analyze_oof(
        oof_frame, schema.fault_classes, schema.healthy_label, val_cfg.get("macro_f1_mode", "fault_only")
    )
    save_json(error_analysis, out_dir / 'error_analysis.json')

    # 3. Fit Final Production Models on 100% of train.csv (strictly zero test data!)
    LOGGER.info("Fitting final production models on 100%% of train.csv (%d rows)...", len(train_df))
    final_fe = CausalFeatureEngine(schema=schema, cfg=cfg)
    X_full, _ = final_fe.fit_transform(train_df, seed=seed)
    final_mask_map = compute_asset_type_fault_mask(train_df, schema)
    final_specialist = _fit_fault_specialist(train_df, y_all_str, schema, cfg, seed)
    final_gbdt = fit_gbdt_fold(X_full, y_all_str, None, None, schema, cfg, train_df_meta=train_df)
    _release_memory()

    final_sota = fit_sota_tabular_fold(train_df, X_full, y_all_str, schema, cfg, seed=seed)
    _release_memory()

    final_nn = None
    if TORCH_AVAILABLE and cfg.get("models", {}).get("use_temporal_nn", True):
        final_nn = fit_temporal_nn_fold(train_df, X_full, y_all_str, None, None, None, schema, cfg, seed=seed)
        _release_memory()

    # Extract top feature importances from LightGBM for README & transparency
    top_features: list[dict[str, Any]] = []
    if ("lgbm" in final_gbdt.risk_models and final_gbdt.risk_models["lgbm"]
            and all(hasattr(model, 'feature_importances_') for model in final_gbdt.risk_models['lgbm'])):
        imp = np.mean([m.feature_importances_ for m in final_gbdt.risk_models["lgbm"]], axis=0)
        order = np.argsort(-imp)[:25]
        top_features = [
            {"feature": final_fe.feature_columns[i], "importance": float(imp[i])}
            for i in order
        ]

    # Save complete reproducible model bundle
    bundle = {
        "schema": schema.to_dict(),
        "cfg": cfg,
        "feature_engine": final_fe,
        "mask_map": final_mask_map,
        "gbdt_models": final_gbdt,
        "tri_fault_specialist": final_specialist,
        "sota_models": final_sota,
        "nn_model": final_nn,
        "postproc": postproc,
    }
    joblib.dump(bundle, out_dir / "model_bundle.joblib", compress=3)

    summary = {
        "data_dir": str(data_dir),
        "n_train_rows": int(len(train_df)),
        "n_features": int(len(final_fe.feature_columns)),
        "torch_used": bool(final_nn is not None),
        "realmlp_used": bool(final_sota is not None and final_sota.risk_model is not None),
        'oof_protocol': 'leave_one_fold_out_all_postprocessing_choices',
        'hyperparameter_selection': 'nested_within_outer_training' if tuned else 'fixed_configuration',
        "cold_snap_alpha": float(postproc.cold_snap_alpha),
        "l2_blend_weight": float(postproc.l2_blend_weight),
        "oof_metrics": oof_metrics,
        "fault_classes": schema.fault_classes,
        "healthy_label": schema.healthy_label,
        "macro_f1_mode": val_cfg.get("macro_f1_mode", "fault_only"),
        "error_analysis": error_analysis,
        "family_metrics": family_metrics,
        "fold_logs": fold_logs,
        "risk_weights": postproc.risk_weights,
        "fault_weights": postproc.fault_weights,
        "class_multipliers": (
            {c: round(float(m), 3) for c, m in zip(schema.fault_classes, postproc.class_multipliers)}
            if postproc.class_multipliers is not None
            else {}
        ),
        "risk_threshold": float(postproc.risk_threshold),
        "top_features": top_features,
    }
    save_json(summary, out_dir / "cv_summary.json")
    LOGGER.info("Saved model bundle and CV summary to %s", out_dir)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config", default="configs/ml_config.yaml")
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--fast", action="store_true", help="Faster smoke-test mode (fewer seeds/epochs)")
    parser.add_argument('--optuna-best', help='Local best-parameter JSON; evaluates with nested fold-local search')
    args = parser.parse_args()
    train_pipeline(
        data_dir=args.data_dir,
        cfg_path=args.config,
        artifacts_dir=args.artifacts_dir,
        fast=args.fast,
        optuna_best_path=args.optuna_best,
    )
