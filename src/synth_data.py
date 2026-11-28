"""Physics-based synthetic sandbox dataset generator matching the exact hackathon spec.

Strictly writes to data_synth/ and starter_synth/ — NEVER touches official data/ or starter/.
Use this ONLY to develop, stress-test anti-leakage guarantees, train/test Soup LLM SFT,
and verify the full product UI before/alongside official hackathon data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import ensure_dir, seed_everything

ASSET_TYPES = ["motor", "pump", "fan", "gearbox"]
WORKSHOPS_TRAIN = ["WS-A", "WS-B", "WS-C", "WS-D"]
WORKSHOPS_UNSEEN = ["WS-E"]

FAULT_COMPATIBILITY: dict[str, list[str]] = {
    "motor": ["bearing_wear", "imbalance", "misalignment", "winding_overheat", "lubrication_loss", "overload"],
    "pump": [
        "bearing_wear",
        "imbalance",
        "misalignment",
        "winding_overheat",
        "lubrication_loss",
        "overload",
        "cavitation",
    ],
    "fan": ["bearing_wear", "imbalance", "misalignment", "winding_overheat", "lubrication_loss", "overload"],
    "gearbox": ["bearing_wear", "imbalance", "misalignment", "lubrication_loss", "overload"],
}


def generate_synthetic_hackathon_data(
    out_data_dir: str | Path = "data_synth",
    out_starter_dir: str | Path = "starter_synth",
    n_train_assets: int = 120,
    n_unseen_test_assets: int = 30,
    n_train_days: int = 240,
    n_test_days: int = 80,
    seed: int = 42,
) -> dict[str, Path]:
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    data_dir = ensure_dir(out_data_dir)
    starter_dir = ensure_dir(out_starter_dir)

    start_date = pd.Timestamp("2025-01-01")
    all_dates = pd.date_range(start_date, periods=n_train_days + n_test_days, freq="D")
    split_date = all_dates[n_train_days]

    # 1. Build assets catalog
    assets_rows = []
    total_assets = n_train_assets + n_unseen_test_assets
    for idx in range(total_assets):
        is_unseen = idx >= n_train_assets
        asset_type = ASSET_TYPES[idx % len(ASSET_TYPES)]
        prefix = {"motor": "M", "pump": "P", "fan": "F", "gearbox": "G"}[asset_type]
        asset_id = f"{prefix}-{idx + 1:03d}"
        workshop = (
            rng.choice(WORKSHOPS_UNSEEN)
            if is_unseen
            else WORKSHOPS_TRAIN[idx % len(WORKSHOPS_TRAIN)]
        )
        nominal_power = float(rng.choice([15, 30, 55, 75, 110, 160, 250]))
        comm_offset_days = int(rng.integers(365, 365 * 10))
        commission_date = (start_date - pd.Timedelta(days=comm_offset_days)).strftime("%Y-%m-%d")
        assets_rows.append(
            {
                "asset_id": asset_id,
                "asset_type": asset_type,
                "workshop": workshop,
                "nominal_power": nominal_power,
                "commission_date": commission_date,
                "_is_unseen": is_unseen,
            }
        )
    assets_meta = pd.DataFrame(assets_rows)

    # 2. Simulate daily sensor trajectories with physical wear + repair resets
    train_records = []
    test_records = []
    test_label_records = []
    row_counter = 1

    for _, asset in assets_meta.iterrows():
        aid = asset["asset_id"]
        atype = asset["asset_type"]
        power = asset["nominal_power"]
        is_unseen = bool(asset["_is_unseen"])
        is_pump = atype == "pump"
        has_winding = atype != "gearbox"

        # Asset-specific healthy baseline offsets (makes cold-start & EB shrinkage realistic)
        base_bt = {"motor": 48.0, "pump": 50.0, "fan": 45.0, "gearbox": 54.0}[atype] + rng.normal(0, 2.5)
        base_wt = (60.0 if has_winding else 52.0) + rng.normal(0, 3.0)
        base_vib = {"motor": 1.6, "pump": 2.0, "fan": 1.8, "gearbox": 2.3}[atype] + rng.normal(0, 0.25)
        base_rpm = {"motor": 1480.0, "pump": 1750.0, "fan": 1150.0, "gearbox": 620.0}[atype]
        base_curr = power * 1.45 + rng.normal(0, 2.0)
        base_press = (6.5 + power * 0.015 + rng.normal(0, 0.4)) if is_pump else np.nan
        base_flow = (80.0 + power * 0.65 + rng.normal(0, 5.0)) if is_pump else np.nan

        sim_dates = all_dates[n_train_days:] if is_unseen else all_dates
        n_days = len(sim_dates)

        # Schedule realistic failure episodes (~1.5% - 2.3% rows preceding fault within 7d)
        fault_events: dict[int, str] = {}
        day_cursor = int(rng.integers(22, 55))
        while day_cursor < n_days - 3:
            if rng.random() < 0.38:
                chosen_fault = str(rng.choice(FAULT_COMPATIBILITY[atype]))
                fault_events[day_cursor] = chosen_fault
                day_cursor += int(rng.integers(38, 95))
            else:
                day_cursor += int(rng.integers(25, 60))

        # Scheduled preventive maintenance resets (non-fault)
        pm_days = set(int(d) for d in range(int(rng.integers(45, 90)), n_days, int(rng.integers(70, 120))))

        days_since_repair = int(rng.integers(10, 90))
        op_hours_cum = float(rng.integers(500, 9000))

        # Smooth latent load regime AR(1)
        load_series = np.empty(n_days)
        load_val = float(rng.uniform(55, 78))
        for t in range(n_days):
            load_val = 0.82 * load_val + 0.18 * rng.uniform(45, 85) + rng.normal(0, 3.0)
            load_series[t] = float(np.clip(load_val, 30.0, 95.0))

        for t, dt in enumerate(sim_dates):
            # Check if a repair just happened (either day after a fault or preventive)
            if (t - 1) in fault_events or t in pm_days:
                days_since_repair = 0
            else:
                days_since_repair += 1

            # Determine active upcoming fault within next 7 days (horizon [t+1..t+7] or t itself)
            active_fault = "healthy"
            days_to_fault = 999
            for f_day, f_code in fault_events.items():
                diff = f_day - t
                if 0 <= diff <= 16:
                    if diff < days_to_fault:
                        days_to_fault = diff
                        if 0 <= diff <= 6:
                            active_fault = f_code

            # Degradation progression curve: ramps over last ~14 days before failure
            prog = 0.0
            active_phys_fault = "healthy"
            for f_day, f_code in fault_events.items():
                diff = f_day - t
                if 0 <= diff <= 15:
                    p = ((16 - diff) / 16.0) ** 1.7
                    if p > prog:
                        prog = p
                        active_phys_fault = f_code

            # Ambient temperature (Kazakhstan continental seasonality: cold winter, hot summer!)
            doy = dt.day_of_year
            ambient = 7.0 - 20.0 * np.cos(2 * np.pi * (doy - 20) / 365.25) + rng.normal(0, 3.2)

            load = load_series[t]
            if active_phys_fault == "overload":
                load = float(np.clip(load + 22.0 * prog + rng.normal(0, 2.0), 40.0, 118.0))

            rpm = base_rpm * (0.94 + 0.10 * (load / 100.0)) + rng.normal(0, 8.0)
            starts = int(rng.poisson(1.4))
            op_hours_day = float(np.clip(22.0 + rng.normal(0, 1.5), 12.0, 24.0))
            op_hours_cum += op_hours_day

            # Healthy physics baselines driven by load, ambient temp, rpm, power
            load_factor = (load - 65.0) / 35.0
            wear_drift = 0.006 * days_since_repair

            bt_mean = base_bt + 0.35 * ambient + 8.5 * load_factor + wear_drift * 4.0 + rng.normal(0, 1.1)
            wt_mean = base_wt + 0.30 * ambient + 12.0 * load_factor + wear_drift * 2.5 + rng.normal(0, 1.3)
            vib_mean = max(0.3, base_vib + 0.35 * load_factor + 0.002 * days_since_repair + rng.normal(0, 0.12))
            vib_1x = max(0.1, vib_mean * (0.42 + rng.normal(0, 0.03)))
            vib_2x = max(0.1, vib_mean * (0.28 + rng.normal(0, 0.03)))
            vib_hf = max(0.1, vib_mean * (0.30 + rng.normal(0, 0.03)))
            current = max(2.0, base_curr * (0.35 + 0.72 * (load / 100.0)) + rng.normal(0, base_curr * 0.02))
            pressure = (
                max(0.5, base_press * (0.85 + 0.22 * (load / 100.0)) + rng.normal(0, 0.14))
                if is_pump
                else np.nan
            )
            flow = (
                max(5.0, base_flow * (0.75 + 0.35 * (load / 100.0)) + rng.normal(0, 2.2))
                if is_pump
                else np.nan
            )

            # Inject physical fault signatures strictly matching the ТЗ table!
            if active_phys_fault == "bearing_wear":
                bt_mean += 18.0 * prog + rng.normal(0, 1.2)
                vib_hf += 2.6 * prog + rng.normal(0, 0.15)
                vib_mean += 2.1 * prog + rng.normal(0, 0.12)
            elif active_phys_fault == "imbalance":
                vib_1x += 3.2 * prog + rng.normal(0, 0.18)
                vib_mean += 2.4 * prog + rng.normal(0, 0.12)
                bt_mean += 2.5 * prog
            elif active_phys_fault == "misalignment":
                vib_2x += 2.9 * prog + rng.normal(0, 0.16)
                vib_mean += 2.0 * prog + rng.normal(0, 0.12)
                bt_mean += 9.5 * prog + rng.normal(0, 1.0)
            elif active_phys_fault == "winding_overheat":
                wt_mean += 26.0 * prog + rng.normal(0, 1.5)
                current += base_curr * 0.04 * prog
                bt_mean += 3.0 * prog
            elif active_phys_fault == "lubrication_loss":
                # Signature: bearing temp climbs sharply while vibration remains normal!
                bt_mean += 22.0 * prog + rng.normal(0, 1.2)
                vib_mean += 0.12 * prog
            elif active_phys_fault == "overload":
                current += base_curr * 0.34 * prog + rng.normal(0, base_curr * 0.02)
                wt_mean += 19.0 * prog + rng.normal(0, 1.2)
                bt_mean += 11.0 * prog + rng.normal(0, 1.0)
            elif active_phys_fault == "cavitation" and is_pump:
                # Signature: unstable pressure & flow (high jitter + efficiency drop) + HF vibration
                pressure = max(0.3, pressure - 1.1 * prog + rng.normal(0, 0.95 * prog + 0.1))
                flow = max(3.0, flow - 14.0 * prog + rng.normal(0, 11.0 * prog + 1.5))
                vib_hf += 2.4 * prog + rng.normal(0, 0.2)
                vib_mean += 1.9 * prog + rng.normal(0, 0.15)

            bt_max = bt_mean + abs(rng.normal(2.5 + 3.0 * prog, 0.8))
            wt_max = wt_mean + abs(rng.normal(3.2 + 4.0 * prog, 1.0))
            vib_max = vib_mean * (1.35 + 0.45 * prog + abs(rng.normal(0, 0.08)))

            record = {
                "row_id": row_counter,
                "asset_id": aid,
                "asset_type": atype,
                "date": dt.strftime("%Y-%m-%d"),
                "bearing_temp_mean": round(float(bt_mean), 3),
                "bearing_temp_max": round(float(bt_max), 3),
                "winding_temp_mean": round(float(wt_mean), 3),
                "winding_temp_max": round(float(wt_max), 3),
                "vib_mean": round(float(vib_mean), 3),
                "vib_max": round(float(vib_max), 3),
                "vib_1x": round(float(vib_1x), 3),
                "vib_2x": round(float(vib_2x), 3),
                "vib_hf": round(float(vib_hf), 3),
                "current": round(float(current), 3),
                "load_pct": round(float(load), 2),
                "rpm": round(float(rpm), 1),
                "pressure": round(float(pressure), 3) if is_pump else np.nan,
                "flow": round(float(flow), 3) if is_pump else np.nan,
                "ambient_temp": round(float(ambient), 2),
                "starts": starts,
                "operating_hours": round(float(op_hours_cum), 1),
                "days_since_repair": int(days_since_repair),
            }
            row_counter += 1

            if dt < split_date and not is_unseen:
                record["fault_7d"] = active_fault
                train_records.append(record)
            else:
                test_records.append(record)
                test_label_records.append({"row_id": record["row_id"], "fault_7d": active_fault})

    assets_df = assets_meta.drop(columns=["_is_unseen"])
    train_df = pd.DataFrame(train_records).sort_values(["date", "asset_id"]).reset_index(drop=True)
    test_df = pd.DataFrame(test_records).sort_values(["date", "asset_id"]).reset_index(drop=True)
    test_labels_df = pd.DataFrame(test_label_records)

    assets_path = data_dir / "assets.csv"
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    test_labels_path = data_dir / "test_labels_sandbox.csv"

    assets_df.to_csv(assets_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    test_labels_df.to_csv(test_labels_path, index=False)

    # Also write sandbox validate.py & evaluate.py mirroring the ТЗ rules
    _write_sandbox_evaluators(starter_dir)

    fault_rate = (train_df["fault_7d"] != "healthy").mean() * 100
    print(
        f"[synth_data] Generated train={len(train_df):,} rows (fault_rate={fault_rate:.2f}%), "
        f"test={len(test_df):,} rows, assets={len(assets_df)} (unseen={n_unseen_test_assets})"
    )
    print(f"[synth_data] Train fault counts:\n{train_df['fault_7d'].value_counts().to_string()}")
    return {
        "assets": assets_path,
        "train": train_path,
        "test": test_path,
        "test_labels": test_labels_path,
    }


def _write_sandbox_evaluators(starter_dir: Path) -> None:
    validate_code = '''"""Sandbox submission validator matching hackathon ТЗ requirements."""
from __future__ import annotations
import sys
import pandas as pd

ALLOWED_FAULTS = {
    "bearing_wear", "imbalance", "misalignment", "winding_overheat",
    "lubrication_loss", "overload", "cavitation", "healthy",
}

def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python validate.py <predictions.csv> <test.csv>")
        sys.exit(1)
    pred = pd.read_csv(sys.argv[1])
    test = pd.read_csv(sys.argv[2])

    required_cols = ["row_id", "risk_7d", "fault_type"]
    missing = [c for c in required_cols if c not in pred.columns]
    assert not missing, f"Missing columns: {missing}"
    assert len(pred) == len(test), f"Row count mismatch: {len(pred)} vs {len(test)}"
    assert set(pred["row_id"]) == set(test["row_id"]), "row_id mismatch with test.csv"
    assert pred["row_id"].is_unique, "Duplicate row_id found"
    assert pred["risk_7d"].notna().all(), "NaN found in risk_7d"
    assert ((pred["risk_7d"] >= 0.0) & (pred["risk_7d"] <= 1.0)).all(), "risk_7d outside [0, 1]"
    invalid_faults = set(pred["fault_type"].astype(str)) - ALLOWED_FAULTS
    assert not invalid_faults, f"Invalid fault_type values: {invalid_faults}"
    print(f"VALIDATION PASSED: {len(pred):,} rows valid.")

if __name__ == "__main__":
    main()
'''
    evaluate_code = '''"""Sandbox evaluator matching hackathon ТЗ metrics (Average Precision + macro-F1 on fault rows)."""
from __future__ import annotations
import sys
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

FAULT_CLASSES = [
    "bearing_wear", "imbalance", "misalignment", "winding_overheat",
    "lubrication_loss", "overload", "cavitation",
]

def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <predictions.csv> <ground_truth.csv>")
        sys.exit(1)
    pred = pd.read_csv(sys.argv[1])
    truth = pd.read_csv(sys.argv[2])
    df = truth.merge(pred, on="row_id", how="inner")
    assert len(df) == len(truth), "Incomplete predictions merge"

    y_bin = (df["fault_7d"] != "healthy").astype(int)
    ap = average_precision_score(y_bin, df["risk_7d"])

    mask = df["fault_7d"] != "healthy"
    macro_f1_fault_only = f1_score(
        df.loc[mask, "fault_7d"],
        df.loc[mask, "fault_type"],
        labels=FAULT_CLASSES,
        average="macro",
        zero_division=0,
    )
    macro_f1_all_rows = f1_score(
        df["fault_7d"],
        df["fault_type"],
        labels=FAULT_CLASSES,
        average="macro",
        zero_division=0,
    )
    print(f"Average Precision (risk_7d):       {ap:.5f}")
    print(f"macro-F1 (fault rows only):        {macro_f1_fault_only:.5f}")
    print(f"macro-F1 (7 faults, all rows):     {macro_f1_all_rows:.5f}")

if __name__ == "__main__":
    main()
'''
    (starter_dir / "validate.py").write_text(validate_code, encoding="utf-8")
    (starter_dir / "evaluate.py").write_text(evaluate_code, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-data-dir", default="data_synth")
    parser.add_argument("--out-starter-dir", default="starter_synth")
    parser.add_argument("--n-train-assets", type=int, default=120)
    parser.add_argument("--n-unseen-assets", type=int, default=30)
    parser.add_argument("--n-train-days", type=int, default=240)
    parser.add_argument("--n-test-days", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_synthetic_hackathon_data(
        out_data_dir=args.out_data_dir,
        out_starter_dir=args.out_starter_dir,
        n_train_assets=args.n_train_assets,
        n_unseen_test_assets=args.n_unseen_assets,
        n_train_days=args.n_train_days,
        n_test_days=args.n_test_days,
        seed=args.seed,
    )
