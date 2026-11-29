"""OOF Ensembling, Adaptive Cold-Start Gate, Level-2 Causal Temporal Meta-Stacker & macro-F1 Post-Processing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.causal import past_history_mask


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def causal_ewm_risk(
    risk: np.ndarray, meta_df: pd.DataFrame, alpha: float,
    aid_col: str = 'asset_id', date_col: str = 'date',
    dsr_col: str | None = 'days_since_repair', fold_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Backward EWM, isolated by asset, repair, calendar gaps and OOF fold."""
    values = np.asarray(risk, dtype=float)
    if alpha <= 0 or not len(values):
        return values.copy()
    work = pd.DataFrame({'aid': meta_df[aid_col].astype(str).to_numpy(),
                         'date': pd.to_datetime(meta_df[date_col]).to_numpy(),
                         'p': values, 'pos': np.arange(len(values)),
                         'fold': np.zeros(len(values)) if fold_ids is None else fold_ids})
    work['dsr'] = pd.to_numeric(meta_df[dsr_col], errors='coerce').to_numpy() if dsr_col and dsr_col in meta_df else np.nan
    work = work.sort_values(['fold', 'aid', 'date', 'pos'])
    reset = (work['aid'].ne(work['aid'].shift()) | work['fold'].ne(work['fold'].shift())
             | work['dsr'].lt(work['dsr'].shift()) | work['date'].diff().gt(pd.Timedelta(days=1)))
    out = np.empty(len(values))
    for _, group in work.groupby(reset.cumsum(), sort=False):
        out[group['pos'].to_numpy()] = group['p'].ewm(alpha=alpha, adjust=False).mean().to_numpy()
    return out


def compute_causal_obs_days(
    df: pd.DataFrame,
    aid_col: str,
    date_col: str,
    history_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """Strictly causal count of past observed days (<= t) per asset_id in original row order."""
    if history_df is not None and len(history_df) > 0:
        h_mask = past_history_mask(df, history_df, aid_col, date_col)
        h_counts = history_df.iloc[h_mask].groupby(aid_col).size().to_dict()
    else:
        h_counts = {}

    work = pd.DataFrame(
        {
            "aid": df[aid_col].to_numpy(),
            "dt": pd.to_datetime(df[date_col]).to_numpy(),
            "orig": np.arange(len(df)),
        }
    ).sort_values(["aid", "dt", "orig"]).reset_index(drop=True)
    local_idx = work.groupby("aid", sort=False).cumcount().to_numpy(dtype=np.float32)
    prior_cnt = np.array([float(h_counts.get(a, 0)) for a in work["aid"]], dtype=np.float32)
    total_obs_sorted = prior_cnt + local_idx

    out = np.empty(len(df), dtype=np.float32)
    out[work["orig"].to_numpy()] = total_obs_sorted
    return out


def build_l2_causal_features(
    l1_logit: np.ndarray,
    snap_logit: np.ndarray | None,
    ovr_risks: np.ndarray | None,
    meta_df: pd.DataFrame,
    aid_col: str,
    date_col: str,
    dsr_col: str | None,
    obs_days: np.ndarray | None,
    cold_horizon_days: float = 14.0,
) -> np.ndarray:
    """Build strictly causal Level-2 temporal features from L1 logits + per-fault OvR specialist risks.

    All rolling/EWM/lag operations run STRICTLY backward (<= t) inside (asset_id, repair_cycle_id),
    restoring exact original row order.
    """
    n = len(l1_logit)
    work = pd.DataFrame(
        {
            "aid": meta_df[aid_col].astype(str).to_numpy(),
            "dt": pd.to_datetime(meta_df[date_col]).to_numpy(),
            "orig": np.arange(n),
            "z": np.asarray(l1_logit, dtype=np.float64),
        }
    )
    if dsr_col and dsr_col in meta_df.columns:
        work["dsr"] = pd.to_numeric(meta_df[dsr_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        work["dsr"] = 0.0

    work = work.sort_values(["aid", "dt", "orig"]).reset_index(drop=True)
    z_s = work["z"]
    p_s = pd.Series(expit(z_s.to_numpy()))

    if dsr_col and dsr_col in meta_df.columns:
        dsr = work["dsr"].to_numpy()
        prev_dsr = work["dsr"].groupby(work["aid"], sort=False).shift(1).to_numpy()
        is_reset = np.where(np.isfinite(prev_dsr) & (dsr < prev_dsr), 1, 0)
        cyc = pd.Series(is_reset).groupby(work["aid"], sort=False).cumsum().to_numpy(dtype=np.int32)
        ck = work["aid"].astype(str) + "__c" + pd.Series(cyc).astype(str)
    else:
        ck = work["aid"].astype(str)

    z_grp = z_s.groupby(ck, sort=False)
    p_grp = p_s.groupby(ck, sort=False)

    ewm2 = z_grp.ewm(span=2, adjust=False, min_periods=1).mean().to_numpy()
    ewm4 = z_grp.ewm(span=4, adjust=False, min_periods=1).mean().to_numpy()
    mean7 = z_grp.rolling(7, min_periods=1).mean().to_numpy()
    max3 = z_grp.rolling(3, min_periods=1).max().to_numpy()
    lag1 = z_grp.shift(1).to_numpy()
    lag3 = z_grp.shift(3).to_numpy()
    delta1 = np.where(np.isfinite(lag1), z_s.to_numpy() - lag1, 0.0)
    delta3 = np.where(np.isfinite(lag3), z_s.to_numpy() - lag3, 0.0)
    frac_hi7 = (
        pd.Series((p_s.to_numpy() > 0.35).astype(np.float64))
        .groupby(ck, sort=False)
        .rolling(7, min_periods=1)
        .mean()
        .to_numpy()
    )
    frac_hi14 = (
        pd.Series((p_s.to_numpy() > 0.25).astype(np.float64))
        .groupby(ck, sort=False)
        .rolling(14, min_periods=1)
        .mean()
        .to_numpy()
    )

    sorted_cols = [
        z_s.to_numpy(),
        ewm2,
        ewm4,
        mean7,
        max3,
        delta1,
        delta3,
        frac_hi7,
        frac_hi14,
    ]
    mat_sorted = np.column_stack(sorted_cols)
    # Restore original row order
    inv = np.empty(n, dtype=int)
    inv[work["orig"].to_numpy()] = np.arange(n)
    mat = mat_sorted[inv]

    extras = []
    if snap_logit is not None:
        extras.append(np.asarray(snap_logit, dtype=np.float64)[:, None])
        if obs_days is not None:
            gate = np.clip(1.0 - np.asarray(obs_days, dtype=np.float64) / cold_horizon_days, 0.0, 1.0)
            extras.append(gate[:, None])
            extras.append((gate * (np.asarray(snap_logit, dtype=np.float64) - np.asarray(l1_logit, dtype=np.float64)))[:, None])
    if ovr_risks is not None and ovr_risks.ndim == 2:
        ovr_logits = _safe_logit(ovr_risks)
        extras.append(ovr_logits)
        extras.append(np.max(ovr_logits, axis=1, keepdims=True))
    if extras:
        mat = np.hstack([mat] + extras)

    return np.nan_to_num(mat, nan=0.0, posinf=10.0, neginf=-10.0)


@dataclass
class EnsemblePostProcessor:
    fault_classes: list[str]
    healthy_label: str = "healthy"
    macro_f1_mode: str = "fault_only"
    risk_weights: dict[str, float] = field(default_factory=dict)
    fault_weights: dict[str, float] = field(default_factory=dict)
    class_multipliers: np.ndarray | None = None
    risk_threshold: float = 0.0
    calibrator: LogisticRegression | None = None
    cold_snap_alpha: float = 0.0
    cold_horizon_days: float = 14.0
    l2_scaler: StandardScaler | None = None
    l2_model: LogisticRegression | None = None
    l2_blend_weight: float = 0.0
    ewm_smooth_alpha: float = 0.0
    weight_trials: int = 64
    optimizer_maxiter: int = 160
    oof_fault_probs_: np.ndarray | None = None
    crossfit_audit_: list[dict] = field(default_factory=list)
    l2_risk_names: list[str] = field(default_factory=list)

    def fit(
        self,
        y_true_str: np.ndarray,
        risk_preds_oof: dict[str, np.ndarray],
        fault_probs_oof: dict[str, np.ndarray],
        calibrate_risk: bool = True,
        obs_days_oof: np.ndarray | None = None,
        ovr_risks_oof: np.ndarray | None = None,
        meta_oof: pd.DataFrame | None = None,
        fold_ids_oof: np.ndarray | None = None,
        aid_col: str = 'asset_id', date_col: str = 'date',
        dsr_col: str | None = 'days_since_repair', use_l2_stacker: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cross-fit *every* learned choice; then refit deployment state on all OOF.

        The full-data fit never supplies the scores returned for CV evaluation.
        Fold identifiers are mandatory so an accidentally in-sample score cannot
        be presented as an honest OOF result.
        """
        y = np.asarray(y_true_str, dtype=object)
        folds = np.asarray(fold_ids_oof) if fold_ids_oof is not None else np.array([])
        if len(folds) != len(y) or len(np.unique(folds)) < 2:
            raise ValueError('Honest postprocessing requires at least two OOF fold IDs.')
        risk = np.empty(len(y)); faults = np.empty(len(y), dtype=object)
        probabilities = np.empty((len(y), len(self.fault_classes)))
        audit = []
        for held in np.unique(folds):
            tr, va = folds != held, folds == held
            child = EnsemblePostProcessor(self.fault_classes, self.healthy_label, self.macro_f1_mode,
                                          weight_trials=self.weight_trials, optimizer_maxiter=self.optimizer_maxiter)
            child._fit_core(y[tr], {k: v[tr] for k, v in risk_preds_oof.items()},
                            {k: v[tr] for k, v in fault_probs_oof.items()}, calibrate_risk,
                            None if obs_days_oof is None else obs_days_oof[tr],
                            None if ovr_risks_oof is None else ovr_risks_oof[tr],
                            None if meta_oof is None else meta_oof.iloc[tr].reset_index(drop=True),
                            folds[tr], aid_col, date_col, dsr_col, use_l2_stacker)
            risk[va], faults[va], probabilities[va] = child.transform(
                {k: v[va] for k, v in risk_preds_oof.items()}, {k: v[va] for k, v in fault_probs_oof.items()},
                None if obs_days_oof is None else obs_days_oof[va],
                None if ovr_risks_oof is None else ovr_risks_oof[va],
                None if meta_oof is None else meta_oof.iloc[va].reset_index(drop=True), aid_col, date_col, dsr_col)
            audit.append({'held_fold': int(held), 'training_folds': np.unique(folds[tr]).astype(int).tolist(),
                          'n_train': int(tr.sum()), 'n_held': int(va.sum())})
        self._fit_core(y, risk_preds_oof, fault_probs_oof, calibrate_risk, obs_days_oof,
                       ovr_risks_oof, meta_oof, folds, aid_col, date_col, dsr_col, use_l2_stacker)
        self.oof_fault_probs_ = probabilities
        self.crossfit_audit_ = audit
        return risk, faults

    def _fit_core(
        self,
        y_true_str: np.ndarray,
        risk_preds_oof: dict[str, np.ndarray],
        fault_probs_oof: dict[str, np.ndarray],
        calibrate_risk: bool = True,
        obs_days_oof: np.ndarray | None = None,
        ovr_risks_oof: np.ndarray | None = None,
        meta_oof: pd.DataFrame | None = None,
        fold_ids_oof: np.ndarray | None = None,
        aid_col: str = "asset_id",
        date_col: str = "date",
        dsr_col: str | None = "days_since_repair",
        use_l2_stacker: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        y_true_str = np.asarray(y_true_str, dtype=object)
        y_bin = (y_true_str != self.healthy_label).astype(int)

        # 1. Optimize L1 logit-blend weights for Average Precision (risk_7d)
        r_names = sorted(risk_preds_oof.keys())
        r_mat = np.column_stack([_safe_logit(risk_preds_oof[k]) for k in r_names])
        if len(r_names) == 1:
            w_r = np.array([1.0])
        else:
            def neg_ap(raw_w: np.ndarray) -> float:
                w = np.exp(raw_w - np.max(raw_w))
                w = w / w.sum()
                return -float(average_precision_score(y_bin, expit(r_mat @ w)))

            best_w = np.ones(len(r_names)) / len(r_names)
            best_score = -neg_ap(np.zeros(len(r_names)))
            rng = np.random.default_rng(42)
            candidates = [*np.eye(len(r_names)), *rng.dirichlet(np.ones(len(r_names)), size=self.weight_trials)]
            for cand in candidates:
                sc = float(average_precision_score(y_bin, expit(r_mat @ cand)))
                if sc > best_score:
                    best_score = sc
                    best_w = cand
            res = minimize(neg_ap, np.log(np.clip(best_w, 1e-4, 1.0)), method="Nelder-Mead", options={"maxiter": self.optimizer_maxiter})
            w_opt = np.exp(res.x - np.max(res.x))
            w_opt = w_opt / w_opt.sum()
            w_r = w_opt if float(average_precision_score(y_bin, expit(r_mat @ w_opt))) >= best_score else best_w

        self.risk_weights = {k: float(w) for k, w in zip(r_names, w_r)}
        blended_logit = r_mat @ w_r

        # 1b. Adaptive Cold-Start Gate toward history-free snap_* models on unseen days 0..13
        snap_keys = [k for k in r_names if k.startswith("snap_")]
        snap_logit = np.mean([_safe_logit(risk_preds_oof[k]) for k in snap_keys], axis=0) if snap_keys else None
        self.cold_snap_alpha = 0.0
        if snap_logit is not None and obs_days_oof is not None:
            gate = np.clip(1.0 - np.asarray(obs_days_oof, dtype=np.float64) / self.cold_horizon_days, 0.0, 1.0)
            if (gate > 0).any():
                base_ap = float(average_precision_score(y_bin, expit(blended_logit)))
                best_alpha = 0.0
                best_ap = base_ap
                for alpha in np.linspace(0.05, 0.95, 19):
                    trial_logit = (1.0 - alpha * gate) * blended_logit + (alpha * gate) * snap_logit
                    ap_try = float(average_precision_score(y_bin, expit(trial_logit)))
                    if ap_try > best_ap + 1e-5:
                        best_ap = ap_try
                        best_alpha = float(alpha)
                self.cold_snap_alpha = best_alpha
                blended_logit = (1.0 - best_alpha * gate) * blended_logit + (best_alpha * gate) * snap_logit

        l1_ap = float(average_precision_score(y_bin, expit(blended_logit)))

        # 1c. Honest Nested Leave-One-Fold-Out Level-2 Causal Temporal Meta-Stacker!
        self.l2_scaler = None
        self.l2_model = None
        self.l2_risk_names = sorted(risk_preds_oof)
        self.l2_blend_weight = 0.0
        self.ewm_smooth_alpha = 0.0
        if (
            use_l2_stacker
            and meta_oof is not None
            and fold_ids_oof is not None
            and len(np.unique(fold_ids_oof)) >= 2
            and y_bin.sum() >= 30
            and len(np.unique(y_bin)) == 2
        ):
            X_l2 = build_l2_causal_features(
                l1_logit=blended_logit,
                snap_logit=snap_logit,
                ovr_risks=ovr_risks_oof,
                meta_df=meta_oof,
                aid_col=aid_col,
                date_col=date_col,
                dsr_col=dsr_col,
                obs_days=obs_days_oof,
                cold_horizon_days=self.cold_horizon_days,
            )
            X_l2 = np.column_stack([X_l2, *[_safe_logit(risk_preds_oof[k]) for k in self.l2_risk_names]])
            # Evaluate nested Leave-One-Fold-Out AP strictly honestly!
            nested_l2_logit = np.zeros(len(y_bin), dtype=np.float64)
            unique_folds = np.unique(fold_ids_oof)
            for f_id in unique_folds:
                tr_m = fold_ids_oof != f_id
                va_m = fold_ids_oof == f_id
                if y_bin[tr_m].sum() < 10 or len(np.unique(y_bin[tr_m])) < 2:
                    nested_l2_logit[va_m] = blended_logit[va_m]
                    continue
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_l2[tr_m])
                X_va_s = sc.transform(X_l2[va_m])
                clf_l2 = LogisticRegression(C=0.20, max_iter=500)
                clf_l2.fit(X_tr_s, y_bin[tr_m])
                nested_l2_logit[va_m] = clf_l2.decision_function(X_va_s)

            # Find best conservative blend weight beta between L1 logit and nested L2 logit
            best_beta = 0.0
            best_nested_ap = l1_ap
            for beta in np.linspace(0.1, 1.0, 19):
                comb = (1.0 - beta) * blended_logit + beta * nested_l2_logit
                ap_c = float(average_precision_score(y_bin, expit(comb)))
                if ap_c > best_nested_ap + 0.0004:
                    best_nested_ap = ap_c
                    best_beta = float(beta)

            if best_beta > 0.0:
                sc_full = StandardScaler()
                X_full_s = sc_full.fit_transform(X_l2)
                clf_full = LogisticRegression(C=0.20, max_iter=500)
                clf_full.fit(X_full_s, y_bin)
                self.l2_scaler = sc_full
                self.l2_model = clf_full
                self.l2_blend_weight = best_beta
                # Keep HONEST nested L2 predictions for OOF scoring!
                blended_logit = (1.0 - best_beta) * blended_logit + best_beta * nested_l2_logit

        # Strictly monotone Platt scaling (preserves 100.00% of AP with zero step plateaus!)
        if calibrate_risk and y_bin.sum() >= 20 and len(np.unique(y_bin)) == 2:
            platt = LogisticRegression(C=10.0)
            platt.fit(blended_logit.reshape(-1, 1), y_bin)
            if float(platt.coef_[0, 0]) > 0.0:
                self.calibrator = platt
                final_risk = np.clip(platt.predict_proba(blended_logit.reshape(-1, 1))[:, 1], 0.0, 1.0)
            else:
                self.calibrator = None
                final_risk = np.clip(expit(blended_logit), 0.0, 1.0)
        else:
            self.calibrator = None
            final_risk = np.clip(expit(blended_logit), 0.0, 1.0)

        # Selected exclusively on this fit's training folds; the outer fit()
        # evaluates the selected policy on the untouched held fold.
        if meta_oof is not None:
            best_ap = float(average_precision_score(y_bin, final_risk)) if y_bin.any() else 0.0
            for alpha in (.35, .55, .75, 1.0):
                candidate = causal_ewm_risk(final_risk, meta_oof, alpha, aid_col, date_col, dsr_col, fold_ids_oof)
                score = float(average_precision_score(y_bin, candidate)) if y_bin.any() else 0.0
                if score > best_ap + .0002:
                    best_ap, self.ewm_smooth_alpha = score, alpha
            final_risk = causal_ewm_risk(final_risk, meta_oof, self.ewm_smooth_alpha, aid_col, date_col, dsr_col, fold_ids_oof)

        # 2. Optimize ensemble weights for 7-class fault probabilities
        f_names = sorted(fault_probs_oof.keys())
        fault_mask = y_bin == 1
        y_fault_only = y_true_str[fault_mask]

        if len(f_names) == 1:
            w_f = np.array([1.0])
        else:
            rng = np.random.default_rng(42)
            best_wf = np.ones(len(f_names)) / len(f_names)
            best_f1 = -1.0
            candidates = [np.ones(len(f_names)) / len(f_names), *np.eye(len(f_names)),
                          *rng.dirichlet(np.ones(len(f_names)), size=self.weight_trials)]
            for cand in candidates:
                p_blend = sum(c * fault_probs_oof[k] for c, k in zip(cand, f_names))
                pred_c = np.array([self.fault_classes[j] for j in np.argmax(p_blend[fault_mask], axis=1)], dtype=object)
                sc = float(f1_score(y_fault_only, pred_c, labels=self.fault_classes, average="macro", zero_division=0))
                if sc > best_f1:
                    best_f1 = sc
                    best_wf = cand
            w_f = best_wf

        self.fault_weights = {k: float(w) for k, w in zip(f_names, w_f)}
        blended_fault_probs = sum(w * fault_probs_oof[k] for w, k in zip(w_f, f_names))

        # 3. Regularized coordinate-ascent optimization of class multipliers for macro-F1 (strictly on OOF!)
        n_c = len(self.fault_classes)
        mult = np.ones(n_c, dtype=np.float64)
        p_f_sub = blended_fault_probs[fault_mask]

        def score_mult(m: np.ndarray) -> float:
            pred = np.array([self.fault_classes[j] for j in np.argmax(p_f_sub * m[None, :], axis=1)], dtype=object)
            score = float(f1_score(y_fault_only, pred, labels=self.fault_classes, average="macro", zero_division=0))
            return score - .002 * float(np.mean(np.log(np.clip(m, .1, 10)) ** 2))

        best_m_score = score_mult(mult)
        for _ in range(3):
            for c_idx in range(n_c):
                best_val = mult[c_idx]
                for factor in np.linspace(0.70, 1.45, 16):
                    trial = mult.copy()
                    trial[c_idx] = factor
                    sc = score_mult(trial)
                    if sc > best_m_score + 1e-4:
                        best_m_score = sc
                        best_val = factor
                mult[c_idx] = best_val
        self.class_multipliers = mult

        if self.macro_f1_mode == "fault_only":
            self.risk_threshold = 0.0
        else:
            best_tau = 0.35
            best_all_f1 = -1.0
            raw_best_cls = np.array(
                [self.fault_classes[j] for j in np.argmax(blended_fault_probs * mult[None, :], axis=1)],
                dtype=object,
            )
            for tau in np.linspace(0.05, 0.85, 81):
                pred_all = np.where(final_risk >= tau, raw_best_cls, self.healthy_label)
                sc = float(f1_score(y_true_str, pred_all, labels=self.fault_classes, average="macro", zero_division=0))
                if sc > best_all_f1:
                    best_all_f1 = sc
                    best_tau = float(tau)
            self.risk_threshold = best_tau

        final_faults = self.apply_fault_decision(final_risk, blended_fault_probs)
        return final_risk, final_faults

    def transform(
        self,
        risk_preds: dict[str, np.ndarray],
        fault_probs: dict[str, np.ndarray],
        obs_days: np.ndarray | None = None,
        ovr_risks: np.ndarray | None = None,
        meta_df: pd.DataFrame | None = None,
        aid_col: str = "asset_id",
        date_col: str = "date",
        dsr_col: str | None = "days_since_repair",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_names = sorted(k for k in self.risk_weights if k in risk_preds)
        if not r_names:
            raise ValueError('No trained risk model family is available for local inference.')
        r_mat = np.column_stack([_safe_logit(risk_preds[k]) for k in r_names])
        w_r = np.array([self.risk_weights[k] for k in r_names])
        w_r = w_r / w_r.sum() if w_r.sum() > 1e-12 else np.ones(len(r_names)) / len(r_names)
        blended_logit = r_mat @ w_r

        snap_keys = [k for k in r_names if k.startswith("snap_")]
        snap_logit = np.mean([_safe_logit(risk_preds[k]) for k in snap_keys], axis=0) if snap_keys else None
        if self.cold_snap_alpha > 0.0 and snap_logit is not None and obs_days is not None:
            gate = np.clip(1.0 - np.asarray(obs_days, dtype=np.float64) / self.cold_horizon_days, 0.0, 1.0)
            blended_logit = (1.0 - self.cold_snap_alpha * gate) * blended_logit + (self.cold_snap_alpha * gate) * snap_logit

        if (
            self.l2_model is not None
            and self.l2_scaler is not None
            and self.l2_blend_weight > 0.0
            and meta_df is not None
        ):
            X_l2 = build_l2_causal_features(
                l1_logit=blended_logit,
                snap_logit=snap_logit,
                ovr_risks=ovr_risks,
                meta_df=meta_df,
                aid_col=aid_col,
                date_col=date_col,
                dsr_col=dsr_col,
                obs_days=obs_days,
                cold_horizon_days=self.cold_horizon_days,
            )
            names = getattr(self, 'l2_risk_names', [])
            if names:
                X_l2 = np.column_stack([X_l2, *[_safe_logit(risk_preds[k]) if k in risk_preds else blended_logit for k in names]])
            l2_logit = self.l2_model.decision_function(self.l2_scaler.transform(X_l2))
            blended_logit = (1.0 - self.l2_blend_weight) * blended_logit + self.l2_blend_weight * l2_logit

        if self.calibrator is not None:
            final_risk = np.clip(self.calibrator.predict_proba(blended_logit.reshape(-1, 1))[:, 1], 0.0, 1.0)
        else:
            final_risk = np.clip(expit(blended_logit), 0.0, 1.0)

        if meta_df is not None and getattr(self, 'ewm_smooth_alpha', 0.0) > 0:
            final_risk = causal_ewm_risk(final_risk, meta_df, self.ewm_smooth_alpha, aid_col, date_col, dsr_col)

        f_names = sorted(k for k in self.fault_weights if k in fault_probs)
        if not f_names:
            raise ValueError('No trained fault model family is available for local inference.')
        total = sum(self.fault_weights[k] for k in f_names)
        blended_fault = (sum(self.fault_weights[k] / total * fault_probs[k] for k in f_names) if total > 1e-12
                         else np.mean([fault_probs[k] for k in f_names], axis=0))
        final_faults = self.apply_fault_decision(final_risk, blended_fault)
        adjusted = blended_fault * (self.class_multipliers if self.class_multipliers is not None else 1.0)
        mass = adjusted.sum(axis=1, keepdims=True)
        adjusted = np.where(mass > 1e-12, adjusted / np.clip(mass, 1e-12, None),
                            np.full_like(adjusted, 1.0 / len(self.fault_classes)))
        return final_risk, final_faults, adjusted

    def apply_fault_decision(self, risk: np.ndarray, fault_probs: np.ndarray) -> np.ndarray:
        mult = self.class_multipliers if self.class_multipliers is not None else np.ones(len(self.fault_classes))
        best_idx = np.argmax(fault_probs * mult[None, :], axis=1)
        best_fault = np.array([self.fault_classes[i] for i in best_idx], dtype=object)
        if self.risk_threshold > 0.0:
            return np.where(risk >= self.risk_threshold, best_fault, self.healthy_label)
        return best_fault
