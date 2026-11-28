"""OOF Ensembling, Monotone Calibration & Metric-Specific macro-F1 Post-Processing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def compute_causal_obs_days(
    df: pd.DataFrame,
    aid_col: str,
    date_col: str,
    history_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """Strictly causal count of past observed days (<= t) per asset_id in original row order."""
    if history_df is not None and len(history_df) > 0:
        min_dt = pd.to_datetime(df[date_col]).min()
        target_assets = set(df[aid_col].unique())
        h_mask = (history_df[aid_col].isin(target_assets) & (pd.to_datetime(history_df[date_col]) < min_dt)).to_numpy(dtype=bool)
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

    def fit(
        self,
        y_true_str: np.ndarray,
        risk_preds_oof: dict[str, np.ndarray],
        fault_probs_oof: dict[str, np.ndarray],
        calibrate_risk: bool = True,
        obs_days_oof: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        y_true_str = np.asarray(y_true_str, dtype=object)
        y_bin = (y_true_str != self.healthy_label).astype(int)

        # 1. Optimize logit-blend weights for Average Precision (risk_7d)
        r_names = sorted(risk_preds_oof.keys())
        r_mat = np.column_stack([_safe_logit(risk_preds_oof[k]) for k in r_names])
        if len(r_names) == 1:
            w_r = np.array([1.0])
        else:
            def neg_ap(raw_w: np.ndarray) -> float:
                w = np.exp(raw_w - np.max(raw_w))
                w = w / w.sum()
                blended = expit(r_mat @ w)
                return -float(average_precision_score(y_bin, blended))

            best_w = np.ones(len(r_names)) / len(r_names)
            best_score = -neg_ap(np.zeros(len(r_names)))
            rng = np.random.default_rng(42)
            for _ in range(250):
                cand = rng.dirichlet(np.ones(len(r_names)))
                sc = float(average_precision_score(y_bin, expit(r_mat @ cand)))
                if sc > best_score:
                    best_score = sc
                    best_w = cand
            res = minimize(neg_ap, np.log(np.clip(best_w, 1e-4, 1.0)), method="Nelder-Mead", options={"maxiter": 350})
            w_opt = np.exp(res.x - np.max(res.x))
            w_opt = w_opt / w_opt.sum()
            if float(average_precision_score(y_bin, expit(r_mat @ w_opt))) >= best_score:
                w_r = w_opt
            else:
                w_r = best_w

        self.risk_weights = {k: float(w) for k, w in zip(r_names, w_r)}
        blended_logit = r_mat @ w_r

        # 1b. Adaptive Cold-Start Gate: smoothly blend toward history-free snap_* models on unseen days 0..13!
        snap_keys = [k for k in r_names if k.startswith("snap_")]
        self.cold_snap_alpha = 0.0
        if snap_keys and obs_days_oof is not None:
            snap_logit = np.mean([_safe_logit(risk_preds_oof[k]) for k in snap_keys], axis=0)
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

        # Strictly monotone Platt scaling (1D LogisticRegression on logit -> preserves 100.00% of AP with zero plateaus!)
        if calibrate_risk and y_bin.sum() >= 20:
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
            for i in range(150):
                cand = np.ones(len(f_names)) / len(f_names) if i == 0 else rng.dirichlet(np.ones(len(f_names)))
                p_blend = sum(c * fault_probs_oof[k] for c, k in zip(cand, f_names))
                pred_c = np.array([self.fault_classes[j] for j in np.argmax(p_blend[fault_mask], axis=1)], dtype=object)
                sc = float(f1_score(y_fault_only, pred_c, labels=self.fault_classes, average="macro", zero_division=0))
                if sc > best_f1:
                    best_f1 = sc
                    best_wf = cand
            w_f = best_wf

        self.fault_weights = {k: float(w) for k, w in zip(f_names, w_f)}
        blended_fault_probs = sum(w * fault_probs_oof[k] for w, k in zip(w_f, f_names))

        # 3. Coordinate-ascent optimization of class multipliers for macro-F1 (strictly on OOF!)
        n_c = len(self.fault_classes)
        mult = np.ones(n_c, dtype=np.float64)
        p_f_sub = blended_fault_probs[fault_mask]

        def score_mult(m: np.ndarray) -> float:
            pred = np.array([self.fault_classes[j] for j in np.argmax(p_f_sub * m[None, :], axis=1)], dtype=object)
            return float(f1_score(y_fault_only, pred, labels=self.fault_classes, average="macro", zero_division=0))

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

        # 4. Choose risk threshold for emitting 'healthy' vs fault class depending on macro_f1_mode
        if self.macro_f1_mode == "fault_only":
            # In Variant A (macro-F1 computed ONLY on true fault rows), emitting 'healthy' on an uncertain
            # fault row only loses Recall without gaining Precision. Keep threshold=0.0 for predictions.csv!
            # (UI dashboard uses ui.risk_medium_threshold to show human-friendly healthy status.)
            self.risk_threshold = 0.0
        else:
            # In Variant B (macro-F1 over 7 fault classes across ALL rows), optimize risk threshold tau!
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_names = sorted(self.risk_weights.keys())
        r_mat = np.column_stack([_safe_logit(risk_preds[k]) for k in r_names])
        w_r = np.array([self.risk_weights[k] for k in r_names])
        blended_logit = r_mat @ w_r

        snap_keys = [k for k in r_names if k.startswith("snap_")]
        if self.cold_snap_alpha > 0.0 and snap_keys and obs_days is not None:
            snap_logit = np.mean([_safe_logit(risk_preds[k]) for k in snap_keys], axis=0)
            gate = np.clip(1.0 - np.asarray(obs_days, dtype=np.float64) / self.cold_horizon_days, 0.0, 1.0)
            blended_logit = (1.0 - self.cold_snap_alpha * gate) * blended_logit + (self.cold_snap_alpha * gate) * snap_logit

        if self.calibrator is not None:
            final_risk = np.clip(self.calibrator.predict_proba(blended_logit.reshape(-1, 1))[:, 1], 0.0, 1.0)
        else:
            final_risk = np.clip(expit(blended_logit), 0.0, 1.0)

        f_names = sorted(self.fault_weights.keys())
        blended_fault = sum(self.fault_weights[k] * fault_probs[k] for k in f_names)
        final_faults = self.apply_fault_decision(final_risk, blended_fault)
        return final_risk, final_faults, blended_fault

    def apply_fault_decision(self, risk: np.ndarray, fault_probs: np.ndarray) -> np.ndarray:
        mult = self.class_multipliers if self.class_multipliers is not None else np.ones(len(self.fault_classes))
        best_idx = np.argmax(fault_probs * mult[None, :], axis=1)
        best_fault = np.array([self.fault_classes[i] for i in best_idx], dtype=object)
        if self.risk_threshold > 0.0:
            return np.where(risk >= self.risk_threshold, best_fault, self.healthy_label)
        return best_fault
