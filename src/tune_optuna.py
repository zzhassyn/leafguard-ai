"""Fast two-head GBDT tuning on the production temporal/unseen CV only.

Usage:
    python -m src.tune_optuna --data-dir data --n-trials 10
    python -m src.tune_optuna --data-dir data_synth --families lgbm --n-trials 2 --max-rounds 50
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, CatBoostError
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.features import CausalFeatureEngine
from src.models_gbdt import apply_fault_mask, compute_asset_type_fault_mask
from src.schema import ResolvedSchema, merge_assets, resolve_schema
from src.utils import LOGGER, load_config, save_json, setup_logging
from src.validation import TemporalFold, evaluate_predictions, make_temporal_unseen_folds


FAMILIES = ("lgbm", "catboost", "xgb")


@dataclass
class PreparedFold:
    fold: TemporalFold
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    val_asset_types: np.ndarray
    mask_map: dict[str, np.ndarray]


def prepare_folds(train_df: pd.DataFrame, schema: ResolvedSchema, cfg: dict[str, Any]) -> list[PreparedFold]:
    """Fit a fresh feature engine and feasibility mask on each training partition once."""
    validation = cfg.get("validation", {})
    seed = int(cfg.get("seed", 42))
    n_folds = int(validation.get("n_temporal_folds", 4))
    embargo = int(validation.get("embargo_days", 7))
    unseen_fraction = float(validation.get("unseen_asset_fraction", 0.20))
    if n_folds < 1 or embargo < 1 or not 0 < unseen_fraction < 1:
        raise ValueError("CV needs positive n_temporal_folds/embargo_days and unseen_asset_fraction in (0, 1).")
    for role in ("target", "date", "asset_id"):
        if not schema.col(role):
            raise ValueError(f"Training data must resolve the {role} column.")
    if not schema.fault_classes or train_df[schema.col("target")].isna().any():
        raise ValueError("Training data needs fault classes and nonmissing targets.")
    folds = make_temporal_unseen_folds(
        train_df, schema, n_folds=n_folds, embargo_days=embargo, unseen_fraction=unseen_fraction, seed=seed
    )
    if not folds:
        raise ValueError("No temporal/unseen folds available; provide more dates and assets in train.csv.")
    prepared = []
    for fold in folds:
        training = train_df.iloc[fold.train_idx].reset_index(drop=True)
        validation_rows = train_df.iloc[fold.val_idx].reset_index(drop=True)
        engine = CausalFeatureEngine(schema=schema, cfg=cfg)
        LOGGER.info("Caching fold %d features: %d train, %d validation rows", fold.fold_id, len(training), len(validation_rows))
        training_features, _ = engine.fit_transform(training, seed=seed + fold.fold_id)
        validation_features, _ = engine.transform(validation_rows, history_df=training)
        asset_type = schema.col("asset_type")
        prepared.append(PreparedFold(
            fold=fold, X_train=training_features, X_val=validation_features,
            y_train=training[schema.col("target")].astype(str).to_numpy(),
            y_val=validation_rows[schema.col("target")].astype(str).to_numpy(),
            val_asset_types=validation_rows[asset_type].astype(str).to_numpy() if asset_type else np.full(len(validation_rows), "all"),
            mask_map=compute_asset_type_fault_mask(training, schema),
        ))
    return prepared


def _suggest_params(trial: optuna.Trial, family: str, fixed_catboost_depths: bool = False) -> dict[str, Any]:
    params = {"learning_rate": trial.suggest_float("learning_rate", 0.025, 0.15, log=True)}
    if family == "catboost":
        params.update(
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            rsm=trial.suggest_float("rsm", 0.35, 0.9),
            border_count=64,
        )
        if not fixed_catboost_depths:
            params['depth'] = trial.suggest_int('depth', 4, 7)
    else:
        depth = trial.suggest_int("max_depth", 3, 7)
        params.update(
            max_depth=depth,
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 0.9),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 15.0, log=True),
        )
        if family == "lgbm":
            params.update(
                num_leaves=min(2 ** depth, trial.suggest_int("num_leaves", 8, 63)),
                min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
                subsample_freq=1,
            )
        else:
            params["min_child_weight"] = trial.suggest_float("min_child_weight", 1.0, 20.0, log=True)
    return params


def _predict_probabilities(
    family: str,
    params: dict[str, Any],
    training_features: pd.DataFrame,
    training_labels: np.ndarray,
    validation_features: pd.DataFrame,
    validation_labels: np.ndarray,
    n_classes: int,
    risk_head: bool,
    seed: int,
    max_rounds: int,
    stopping_rounds: int,
    threads: int,
) -> np.ndarray:
    """Encode only observed training classes, then realign probabilities to the global schema."""
    probabilities = np.zeros((len(validation_features), n_classes), dtype=float)
    observed, local_labels = np.unique(training_labels, return_inverse=True)
    if not len(observed):
        probabilities[:] = 1.0 / n_classes
        return probabilities
    if len(observed) == 1:
        probabilities[:, observed[0]] = 1.0
        return probabilities
    validation_mask = np.isin(validation_labels, observed)
    local_validation_labels = np.searchsorted(observed, validation_labels[validation_mask])
    # Outer validation labels are used only for scoring. Iteration selection
    # from those labels would bias every reported trial's held-out prediction.
    use_validation = False
    validation_set = (validation_features.iloc[validation_mask], local_validation_labels)
    if risk_head:
        positive_rate = float(training_labels.mean())
        positive_weight = min(20.0, float(np.sqrt((1 - positive_rate) / positive_rate)))
        weights = np.where(training_labels == 1, positive_weight, 1.0)
    else:
        weights = compute_sample_weight("balanced", local_labels)
    if family == "lgbm":
        metric = "average_precision" if risk_head else "multi_logloss" if len(observed) > 2 else "binary_logloss"
        model = LGBMClassifier(
            **params, n_estimators=max_rounds, random_state=seed, n_jobs=threads, verbosity=-1, metric=metric
        )
        fit_args = {"sample_weight": weights}
        if use_validation:
            fit_args.update(eval_set=[validation_set], callbacks=[early_stopping(stopping_rounds, verbose=False), log_evaluation(0)])
        model.fit(training_features, local_labels, **fit_args)
    elif family == "catboost":
        loss = "Logloss" if len(observed) == 2 else "MultiClass"
        cat_params = dict(params)
        if str(cat_params.get('task_type', 'CPU')).upper() == 'GPU':
            cat_params.pop('rsm', None)
        model = CatBoostClassifier(
            **cat_params, iterations=max_rounds, random_seed=seed, thread_count=threads,
            loss_function=loss, eval_metric="PRAUC:use_weights=false" if risk_head else loss,
            allow_writing_files=False, verbose=False,
        )
        fit_args = {"sample_weight": weights}
        if use_validation:
            fit_args.update(eval_set=validation_set, early_stopping_rounds=stopping_rounds)
        try:
            model.fit(training_features, local_labels, **fit_args)
        except CatBoostError as error:
            message = str(error).lower()
            if str(cat_params.get('task_type', 'CPU')).upper() != 'GPU' or not any(t in message for t in ('cuda', 'gpu', 'driver')):
                raise
            LOGGER.warning('CatBoost GPU unavailable in tuning; retrying on CPU: %s', error)
            cat_params['task_type'] = 'CPU'
            cat_params.pop('devices', None)
            model = CatBoostClassifier(**cat_params, iterations=max_rounds, random_seed=seed,
                thread_count=threads, loss_function=loss, allow_writing_files=False, verbose=False)
            model.fit(training_features, local_labels, **fit_args)
    else:
        multiclass = len(observed) > 2
        model_args = dict(
            params, n_estimators=max_rounds, random_state=seed, n_jobs=threads, tree_method="hist",
            objective="multi:softprob" if multiclass else "binary:logistic",
            eval_metric="aucpr" if risk_head else "mlogloss" if multiclass else "logloss",
        )
        if multiclass:
            model_args["num_class"] = len(observed)
        if use_validation:
            model_args["early_stopping_rounds"] = stopping_rounds
        model = XGBClassifier(**model_args)
        fit_args = {"sample_weight": weights, "verbose": False}
        if use_validation:
            fit_args["eval_set"] = [validation_set]
        model.fit(training_features, local_labels, **fit_args)
    probabilities[:, observed[np.asarray(model.classes_, dtype=int)]] = model.predict_proba(validation_features)
    return probabilities


def predict_fold(
    prepared: PreparedFold,
    schema: ResolvedSchema,
    family: str,
    params: dict[str, Any],
    seed: int = 42,
    max_rounds: int = 300,
    stopping_rounds: int = 40,
    threads: int = 4,
    macro_f1_mode: str = "fault_only",
    catboost_depths: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one risk and one conditional-fault model without OOF-fitted postprocessing."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family: {family}")
    risk_training = (prepared.y_train != schema.healthy_label).astype(int)
    risk_validation = (prepared.y_val != schema.healthy_label).astype(int)
    depth_options = catboost_depths if family == 'catboost' and catboost_depths else [None]
    risk = np.mean([_predict_probabilities(
        family, {**params, **({'depth': depth} if depth is not None else {})},
        prepared.X_train, risk_training, prepared.X_val, risk_validation,
        2, True, seed, max_rounds, stopping_rounds, threads,
    )[:, 1] for depth in depth_options], axis=0)
    training_faults = risk_training.astype(bool)
    label_indices = {label: index for index, label in enumerate(schema.fault_classes)}
    fault_training = np.array([label_indices[label] for label in prepared.y_train[training_faults]], dtype=int)
    fault_validation = np.array([label_indices.get(label, -1) for label in prepared.y_val], dtype=int)
    probabilities = np.mean([_predict_probabilities(
        family, {**params, **({'depth': depth} if depth is not None else {})},
        prepared.X_train.iloc[training_faults], fault_training, prepared.X_val, fault_validation,
        len(schema.fault_classes), False, seed, max_rounds, stopping_rounds, threads,
    ) for depth in depth_options], axis=0)
    probabilities = apply_fault_mask(probabilities, prepared.val_asset_types, prepared.mask_map)
    faults = np.asarray(schema.fault_classes, dtype=object)[np.argmax(probabilities, axis=1)]
    if macro_f1_mode == "all_rows":
        faults = np.where(risk >= 0.5, faults, schema.healthy_label)
    return risk, faults


def run_studies(
    prepared: list[PreparedFold],
    schema: ResolvedSchema,
    cfg: dict[str, Any],
    families: list[str] | tuple[str, ...] = FAMILIES,
    n_trials: int = 10,
    max_rounds: int = 300,
    stopping_rounds: int = 40,
    threads: int = 4,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Maximize pooled OOF AP and macro-F1 independently; return every Pareto-optimal trial."""
    if not prepared or not families or any(family not in FAMILIES for family in families):
        raise ValueError("Provide cached temporal folds and at least one valid model family.")
    if min(n_trials, max_rounds, stopping_rounds, threads) < 1 or (timeout is not None and timeout <= 0):
        raise ValueError("Trial, round, thread, and timeout budgets must be positive.")
    seed = int(cfg.get("seed", 42))
    mode = cfg.get("validation", {}).get("macro_f1_mode", "fault_only")
    if mode not in {"fault_only", "all_rows"}:
        raise ValueError("macro_f1_mode must be fault_only or all_rows.")
    truth = np.concatenate([cached.y_val for cached in prepared])
    unseen = np.concatenate([cached.fold.val_is_unseen for cached in prepared])
    result: dict[str, Any] = {
        "objectives": ["ap", "macro_f1"], "directions": ["maximize", "maximize"], "seed": seed,
        "macro_f1_mode": mode, "fault_classes": schema.fault_classes, "config": cfg,
        "max_rounds": max_rounds, "stopping_rounds": stopping_rounds, "threads": threads,
        "n_trials_per_family": n_trials, "timeout_per_family": timeout,
        "folds": [{"fold": cached.fold.fold_id, "n_train": len(cached.y_train), "n_val": len(cached.y_val),
                   "n_unseen": int(cached.fold.val_is_unseen.sum()),
                   "train_end_date": str(cached.fold.train_end_date), "val_start_date": str(cached.fold.val_start_date),
                   "val_end_date": str(cached.fold.val_end_date)} for cached in prepared],
        "families": {},
    }
    for family in dict.fromkeys(families):
        study = optuna.create_study(
            study_name=f"{family}_temporal_unseen", directions=["maximize", "maximize"],
            sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(5, n_trials)),
        )

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            model_cfg = cfg.get('models', {})
            depths = model_cfg.get('catboost_depths') if family == 'catboost' else None
            params = _suggest_params(trial, family, fixed_catboost_depths=bool(depths))
            if family == 'catboost':
                params['task_type'] = model_cfg.get('catboost_task_type', model_cfg.get('catboost_params', {}).get('task_type', 'CPU'))
                if str(params['task_type']).upper() == 'GPU':
                    params.pop('rsm', None)
            elif family == 'xgb':
                params['device'] = model_cfg.get('xgb_device', model_cfg.get('xgb_params', {}).get('device', 'cpu'))
            risks, faults, fold_metrics = [], [], []
            for cached in prepared:
                risk, fault = predict_fold(
                    cached, schema, family, params, seed, max_rounds, stopping_rounds, threads, mode, depths
                )
                risks.append(risk)
                faults.append(fault)
                metrics = evaluate_predictions(cached.y_val, risk, fault, schema.fault_classes, schema.healthy_label, mode, cached.fold.val_is_unseen)
                fold_metrics.append({"fold": cached.fold.fold_id, **metrics})
            metrics = evaluate_predictions(truth, np.concatenate(risks), np.concatenate(faults), schema.fault_classes, schema.healthy_label, mode, unseen)
            trial.set_user_attr("model_params", params)
            trial.set_user_attr("metrics", metrics)
            trial.set_user_attr("fold_metrics", fold_metrics)
            return metrics["ap"], metrics["macro_f1"]

        with threadpool_limits(limits=threads):
            study.optimize(objective, n_trials=n_trials, timeout=timeout)
        trials = [
            {"number": trial.number, "ap": trial.values[0], "macro_f1": trial.values[1],
             "params": trial.user_attrs["model_params"], "metrics": trial.user_attrs["metrics"],
             "fold_metrics": trial.user_attrs["fold_metrics"]}
            for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE
        ]
        pareto_numbers = {trial.number for trial in study.best_trials}
        result["families"][family] = {
            "trials": trials, "pareto_trials": [trial for trial in trials if trial["number"] in pareto_numbers],
        }
    return result


def select_best_parameters(result: dict[str, Any]) -> tuple[dict, dict]:
    """Persist the searched round budget with each selected family configuration."""
    models, selection = {}, {}
    for family, study in result['families'].items():
        best = max(study['pareto_trials'], key=lambda trial: 40 * trial['ap'] + 25 * trial['macro_f1'])
        params = dict(best['params'])
        params['iterations' if family == 'catboost' else 'n_estimators'] = int(result['max_rounds'])
        models[family + '_params'] = params
        selection[family] = {'trial': best.get('number'), 'ap': best['ap'], 'macro_f1': best['macro_f1'],
                             'criterion': '40*AP + 25*macro_F1'}
    return models, selection


def tune_pipeline(
    data_dir: str | Path,
    cfg_path: str | Path = "configs/ml_config.yaml",
    out_path: str | Path | None = None,
    **study_options: Any,
) -> dict[str, Any]:
    setup_logging()
    cfg = load_config(cfg_path)
    tuning_cfg = cfg.get('tuning', {})
    study_options.setdefault('max_rounds', int(tuning_cfg.get('max_rounds', 300)))
    study_options.setdefault('threads', int(tuning_cfg.get('threads', 4)))
    data_dir = Path(data_dir)
    assets_path = data_dir / "assets.csv"
    assets = pd.read_csv(assets_path) if assets_path.exists() else None
    training = merge_assets(pd.read_csv(data_dir / "train.csv"), assets, cfg)
    schema = resolve_schema(training, cfg)
    threads = int(study_options.get("threads", 4))
    if threads < 1:
        raise ValueError("threads must be positive.")
    with threadpool_limits(limits=threads):
        prepared = prepare_folds(training, schema, cfg)
    result = run_studies(prepared, schema, cfg, **study_options)
    result['models'], result['selection'] = select_best_parameters(result)
    result['selection_note'] = 'Trial selection scores are search diagnostics; use fresh/nested evaluation to measure hyperparameter-selection generalization.'
    result["data_dir"] = str(data_dir)
    destination = Path(out_path or tuning_cfg.get('output') or Path(cfg.get('paths', {}).get('artifacts_dir', 'artifacts')) / 'optuna_summary.json')
    save_json(result, destination)
    LOGGER.info("Saved tuning results to %s", destination)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config", default="configs/ml_config.yaml")
    parser.add_argument("--out")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--n-trials", type=int, default=10, help="Trial budget per family")
    parser.add_argument("--max-rounds", type=int, default=None, help='Defaults to tuning.max_rounds in the config')
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--timeout", type=float, help="Seconds per family, excluding feature preparation; checked between trials")
    args = parser.parse_args()
    try:
        options = {key: value for key, value in {'max_rounds': args.max_rounds, 'threads': args.threads}.items() if value is not None}
        result = tune_pipeline(
            args.data_dir, args.config, args.out, families=args.families, n_trials=args.n_trials,
            **options, stopping_rounds=args.early_stopping_rounds, timeout=args.timeout,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    for family, results in result["families"].items():
        for trial in results["pareto_trials"]:
            print(f"{family} trial {trial['number']}: AP={trial['ap']:.5f}, macro-F1={trial['macro_f1']:.5f}")


if __name__ == "__main__":
    main()
