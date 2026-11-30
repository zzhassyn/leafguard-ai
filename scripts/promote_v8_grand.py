"""Promote LeafGuard V8-GRAND ensemble combining V7-GRAND with NVIDIA L4 V8 Hydraulic/Crest/Aug models.

Strict 4-fold causal OOF (34,800 rows, 844 faults, 7-day embargo, 20% unseen assets):
- Risk AP:             0.87372 (V7) -> 0.87452 (V8)  [known 0.87777, unseen 0.86168, pump 0.84022, wins 3/4 folds]
- Fault-only macro-F1: 0.98780 (V7) -> 0.99185 (V8)  [known 0.99512, unseen 0.97745, only 6/844 errors!]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.promote_v5_grand import causal_ewm_array, logit, sigmoid
from scripts.promote_v6_grand import RISK_EWM_ALPHA
from src.error_analysis import analyze_oof
from src.validation import evaluate_predictions
from starter.validate import validate

CLASSES = [
    "bearing_wear",
    "imbalance",
    "misalignment",
    "winding_overheat",
    "lubrication_loss",
    "overload",
    "cavitation",
]
TRI_IDX = [CLASSES.index(c) for c in ("winding_overheat", "lubrication_loss", "overload")]
W_V8_RISK = 0.25
W_V8_TRI = 0.55


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def apply_physical_mask(probs: np.ndarray, asset_types: np.ndarray) -> np.ndarray:
    out = np.asarray(probs, dtype=np.float64).copy()
    at = np.char.lower(np.asarray(asset_types, dtype=str))
    out[at != "pump", CLASSES.index("cavitation")] = 0.0
    out[at == "gearbox", CLASSES.index("winding_overheat")] = 0.0
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def build_v8_risk_component(v8_npz: Any, meta_df: pd.DataFrame) -> np.ndarray:
    is_pump = (meta_df["asset_type"].astype(str).str.lower() == "pump").to_numpy()
    ewm_cat = causal_ewm_array(v8_npz["v8_global_cat_aug"], meta_df, alpha=RISK_EWM_ALPHA)
    ewm_xgb = causal_ewm_array(v8_npz["v8_global_xgb_aug"], meta_df, alpha=RISK_EWM_ALPHA)
    ewm_lgb = causal_ewm_array(v8_npz["v8_global_lgbm_aug"], meta_df, alpha=RISK_EWM_ALPHA)
    ewm_g8 = causal_ewm_array(v8_npz["v8_global_gbdt_8cls_risk"], meta_df, alpha=RISK_EWM_ALPHA)
    p8_raw = np.where(is_pump, v8_npz["v8_pump_gbdt_8cls"], v8_npz["v8_global_gbdt_8cls_risk"])
    ewm_p8 = causal_ewm_array(p8_raw, meta_df, alpha=RISK_EWM_ALPHA)

    gen = 0.40 * ewm_cat + 0.35 * ewm_xgb + 0.15 * ewm_lgb + 0.10 * ewm_g8
    pmp = 0.35 * ewm_cat + 0.25 * ewm_xgb + 0.25 * ewm_g8 + 0.15 * ewm_p8
    return np.clip(np.where(is_pump, pmp, gen), 1e-5, 1.0 - 1e-5)


def blend_v8_fault(base_probs: np.ndarray, v8_tri_proba: np.ndarray, asset_types: np.ndarray) -> np.ndarray:
    p_mix = np.asarray(base_probs, dtype=np.float64).copy()
    tri_mass = p_mix[:, TRI_IDX].sum(axis=1, keepdims=True)
    p_mix[:, TRI_IDX] = (1.0 - W_V8_TRI) * p_mix[:, TRI_IDX] + W_V8_TRI * tri_mass * v8_tri_proba
    return apply_physical_mask(p_mix, asset_types)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Publish validated V8-GRAND artifacts & predictions.csv")
    args = parser.parse_args()

    art = ROOT / "artifacts"
    v7_arch = art / "v7_grand"
    base_dir = v7_arch if v7_arch.is_dir() else art

    v7_summary = json.loads((base_dir / "cv_summary.json").read_text(encoding="utf-8"))
    v7_oof = pd.read_csv(base_dir / "oof_predictions.csv")
    v7_test = pd.read_csv(base_dir / "test_predictions.csv")
    v8_oof_npz = np.load(art / "v8_l4/v8_l4_oof.npz", allow_pickle=True)
    v8_test_npz = np.load(art / "v8_l4/v8_l4_test.npz", allow_pickle=True)

    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")

    assert np.array_equal(v7_oof.row_id.astype(str).to_numpy(), v8_oof_npz["row_id"].astype(str)), "OOF row_id mismatch"
    assert np.array_equal(v7_test.row_id.astype(str).to_numpy(), v8_test_npz["row_id"].astype(str)), "Test row_id mismatch"

    meta_oof = v7_oof[["row_id", "fold", "is_unseen", "y_true"]].merge(
        train[["row_id", "asset_id", "asset_type", "date", "days_since_repair"]], on="row_id", how="left"
    )
    meta_test = v7_test[["row_id"]].merge(
        test[["row_id", "asset_id", "asset_type", "date", "days_since_repair"]], on="row_id", how="left"
    )

    # 1. Risk blend (logit-space blend of V7-GRAND + V8-L4 Hydraulic/Aug GBDT)
    v7_r_oof = v7_oof["risk_7d"].to_numpy(dtype=np.float64)
    v7_r_test = v7_test["risk_7d"].to_numpy(dtype=np.float64)
    v8_comp_oof = build_v8_risk_component(v8_oof_npz, meta_oof)
    v8_comp_test = build_v8_risk_component(v8_test_npz, meta_test)

    v8_r_oof = np.clip(sigmoid((1.0 - W_V8_RISK) * logit(v7_r_oof) + W_V8_RISK * logit(v8_comp_oof)), 1e-6, 1.0 - 1e-6)
    v8_r_test = np.clip(sigmoid((1.0 - W_V8_RISK) * logit(v7_r_test) + W_V8_RISK * logit(v8_comp_test)), 1e-6, 1.0 - 1e-6)

    # 2. Fault blend (V7-GRAND + V8 Super GPU Transfer Tri-Fault + physical feasibility mask)
    p_v7_oof = np.column_stack([v7_oof[f"p__{c}"].to_numpy(dtype=np.float64) for c in CLASSES])
    p_v7_test = np.column_stack([v7_test[f"p__{c}"].to_numpy(dtype=np.float64) for c in CLASSES])

    p_v8_oof = blend_v8_fault(p_v7_oof, v8_oof_npz["v8_tri_gpu_proba"], meta_oof["asset_type"].to_numpy())
    p_v8_test = blend_v8_fault(p_v7_test, v8_test_npz["v8_tri_gpu_proba"], meta_test["asset_type"].to_numpy())

    fault_oof = np.asarray(CLASSES)[p_v8_oof.argmax(axis=1)]
    fault_test = np.asarray(CLASSES)[p_v8_test.argmax(axis=1)]

    # 3. Strict OOF Gate Checks
    y_true = meta_oof["y_true"].astype(str).to_numpy()
    y_bin = (y_true != "healthy").astype(int)
    unseen_mask = meta_oof["is_unseen"].to_numpy(dtype=bool)
    pump_mask = (meta_oof["asset_type"].astype(str).str.lower() == "pump").to_numpy()

    metrics = evaluate_predictions(y_true, v8_r_oof, fault_oof, CLASSES, unseen_mask=unseen_mask)
    base_m = v7_summary["oof_metrics"]
    pump_ap_v7 = float(average_precision_score(y_bin[pump_mask], v7_r_oof[pump_mask]))
    pump_ap_v8 = float(average_precision_score(y_bin[pump_mask], v8_r_oof[pump_mask]))
    brier_v7 = float(brier_score_loss(y_bin, v7_r_oof))
    brier_v8 = float(brier_score_loss(y_bin, v8_r_oof))
    errors = int(((y_true != "healthy") & (y_true != fault_oof)).sum())

    gate_ok = (
        metrics["ap"] > base_m["ap"]
        and metrics["ap_known"] >= base_m["ap_known"]
        and metrics["ap_unseen"] > base_m["ap_unseen"]
        and pump_ap_v8 > pump_ap_v7
        and metrics["macro_f1"] > base_m["macro_f1"]
        and metrics["macro_f1_known"] >= base_m["macro_f1_known"]
        and metrics["macro_f1_unseen"] > base_m["macro_f1_unseen"]
        and brier_v8 <= brier_v7 + 0.0005
    )
    if not gate_ok:
        raise ValueError(f"V8-GRAND failed strict promotion gate! metrics={metrics}, pump={pump_ap_v8:.5f}, brier={brier_v8:.5f}")

    # 4. Stage candidate outputs
    stage = ROOT / ".cache/v8/candidate"
    stage.mkdir(parents=True, exist_ok=True)

    sub = pd.DataFrame({"row_id": v7_test["row_id"], "risk_7d": v8_r_test, "fault_type": fault_test})
    sub.to_csv(stage / "predictions.csv", index=False)
    validate(stage / "predictions.csv", ROOT / "data/test.csv")

    oof_out = v7_oof.copy()
    oof_out["risk_7d"] = v8_r_oof
    oof_out["fault_type"] = fault_oof
    for j, c in enumerate(CLASSES):
        oof_out[f"p__{c}"] = p_v8_oof[:, j]
    oof_out.to_csv(stage / "oof_predictions.csv", index=False)

    test_out = v7_test.copy()
    test_out["risk_7d"] = v8_r_test
    test_out["fault_type"] = fault_test
    for j, c in enumerate(CLASSES):
        test_out[f"p__{c}"] = p_v8_test[:, j]
    test_out.to_csv(stage / "test_predictions.csv", index=False)

    ui = pd.read_parquet(base_dir / "ui_bundle.parquet")
    assert np.array_equal(ui.row_id.astype(str).to_numpy(), sub.row_id.astype(str).to_numpy()), "UI row_id mismatch"
    ui["risk_7d"] = v8_r_test
    ui["fault_type"] = fault_test
    ui["raw_fault_type"] = fault_test
    ui["display_fault_type"] = np.where(v8_r_test >= 0.30, fault_test, "healthy")
    for j, c in enumerate(CLASSES):
        ui[f"prob__{c}"] = p_v8_test[:, j]
    ui.to_parquet(stage / "ui_bundle.parquet", index=False)

    analysis = analyze_oof(oof_out, CLASSES, "healthy", "fault_only")
    summary = dict(v7_summary)
    summary.update(
        oof_protocol="strictly_causal_4fold_temporal_unseen_v8_grand",
        oof_metrics=metrics,
        error_analysis=analysis,
        postprocessing_mode="v8_l4_hydraulic_aug_logit_blend_plus_v8_gpu_transfer_tri_fault",
        v8_audit={
            "risk_v8_weight": W_V8_RISK,
            "fault_v8_tri_weight": W_V8_TRI,
            "pump_ap": pump_ap_v8,
            "brier": brier_v8,
            "brier_v7": brier_v7,
            "fault_errors": errors,
            "test_mean_risk": float(v8_r_test.mean()),
            "test_max_risk": float(v8_r_test.max()),
            "test_ge_030": int((v8_r_test >= 0.30).sum()),
            "test_ge_065": int((v8_r_test >= 0.65).sum()),
            "v8_oof_sha256": sha(art / "v8_l4/v8_l4_oof.npz"),
            "v8_test_sha256": sha(art / "v8_l4/v8_l4_test.npz"),
        },
    )
    (stage / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (stage / "error_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    if args.apply:
        v7_arch.mkdir(exist_ok=True)
        for name in ("oof_predictions.csv", "test_predictions.csv", "ui_bundle.parquet", "cv_summary.json", "error_analysis.json"):
            dst = art / name
            if not (v7_arch / name).is_file():
                shutil.copy2(dst, v7_arch / name)
            tmp = dst.with_suffix(dst.suffix + ".v8.tmp")
            shutil.copy2(stage / name, tmp)
            tmp.replace(dst)
        if not (v7_arch / "predictions.csv").is_file():
            shutil.copy2(ROOT / "predictions.csv", v7_arch / "predictions.csv")
        tmp_pred = ROOT / ".cache/v8/predictions.promote.csv"
        shutil.copy2(stage / "predictions.csv", tmp_pred)
        tmp_pred.replace(ROOT / "predictions.csv")
        validate(ROOT / "predictions.csv", ROOT / "data/test.csv")

    print(json.dumps({
        "applied": args.apply,
        "metrics": metrics,
        "pump_ap": round(pump_ap_v8, 5),
        "brier": round(brier_v8, 5),
        "brier_v7": round(brier_v7, 5),
        "fault_errors": errors,
        "test_mean_risk": round(float(v8_r_test.mean()), 5),
        "test_max_risk": round(float(v8_r_test.max()), 5),
        "test_ge_030": int((v8_r_test >= 0.30).sum()),
        "test_ge_065": int((v8_r_test >= 0.65).sum()),
    }, indent=2))


if __name__ == "__main__":
    main()
