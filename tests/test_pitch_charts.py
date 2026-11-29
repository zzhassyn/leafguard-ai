"""Offline chart fixtures: no training, model loading, or raw input files."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_pitch_charts.py"
CLASSES = ["bearing_wear", "imbalance", "misalignment", "winding_overheat",
           "lubrication_loss", "overload", "cavitation"]


def module():
    assert SCRIPT.exists(), "The artifact-only pitch chart generator is missing"
    spec = importlib.util.spec_from_file_location("pitch_charts", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def write_summary(path, ap=.81, f1=.91):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "fault_classes": CLASSES, "macro_f1_mode": "fault_only",
        "oof_metrics": {"ap": ap, "macro_f1_fault_only": f1},
        "family_metrics": {"risk_lgbm": {"ap_known": .82, "ap_unseen": .73}},
    }), encoding="utf-8")


def test_absent_then_present_v4_is_discovered_without_placeholder_scores(tmp_path):
    write_summary(tmp_path / "v3_backup" / "cv_summary.json")
    before = module().load_pitch_data(tmp_path)
    assert [v["label"] for v in before["versions"]] == ["Official baseline", "V1", "V2", "V3"]
    assert before["versions"][0]["ap"] is None
    assert before["v4_status"] == "pending"
    write_summary(tmp_path / "v4_max" / "cv_summary.json", ap=.84, f1=.94)
    after = module().load_pitch_data(tmp_path)
    assert after["versions"][-1]["label"] == "V4"
    assert after["versions"][-1]["ap"] == .84
    assert after["v4_status"] == "available"
    assert "cross-fitted" not in after["versions"][-1]["scope"].lower()


def test_missing_family_and_fault_only_values_are_not_inferred_from_aggregate(tmp_path):
    summary = {"oof_metrics": {"ap": .9, "macro_f1": .99},
               "error_analysis": {"per_class": {CLASSES[0]: {"f1": .98}}},
               "family_metrics": {"risk_lgbm": {"ap_known": .85}}}
    (tmp_path / "cv_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    data = module().load_pitch_data(tmp_path)
    assert data["families"][0]["ap_known"] == .85
    assert data["families"][0]["ap_unseen"] is None
    assert all(row["f1"] is None for row in data["per_fault"])
    assert len(data["per_fault"]) == 7
    assert data["versions"][-1]["macro_f1_fault_only"] is None


def test_labeled_oof_recovers_fault_only_f1_without_healthy_false_positives(tmp_path):
    write_summary(tmp_path / "cv_summary.json")
    pd.DataFrame({"y_true": ["healthy", "bearing_wear", "imbalance"],
                  "fault_type": ["bearing_wear", "bearing_wear", "imbalance"],
                  "risk_7d": [.1, .9, .8]}).to_csv(tmp_path / "oof_predictions.csv", index=False)
    data = module().load_pitch_data(tmp_path)
    assert data["per_fault"][0]["f1"] == 1.0
    assert data["per_fault"][0]["support"] == 1
    assert "oof_predictions.csv" in data["per_fault_source"]


def test_case_uses_past_only_real_norms_repairs_and_preserves_missing_risk(tmp_path):
    write_summary(tmp_path / "cv_summary.json")
    frame = pd.DataFrame({
        "asset_id": ["A", "A", "A", "A", "B"],
        "date": ["2025-01-03", "2025-01-04", "2025-01-05", "2025-01-06", "2025-01-05"],
        "risk_7d": [.3, .9, .7, .2, .1],
        "days_since_repair": [8, 0, 1, 2, 4],
        "vibration_mean_mm_s": [4., 5., 6., 7., 1.],
        "exp__vibration_mean_mm_s": [2., 2., 2., 2., 1.],
    })
    frame.to_parquet(tmp_path / "ui_bundle.parquet", index=False)
    pd.DataFrame({"asset_id": ["A"], "date": ["2025-01-02"],
                  "days_since_repair": [7], "vibration_mean_mm_s": [3.],
                  "exp__vibration_mean_mm_s": [2.]}).to_parquet(tmp_path / "ui_history_tail.parquet", index=False)
    case = module().load_pitch_data(tmp_path)["case"]
    assert case["asset_id"] == "A"
    assert case["selected_date"] == "2025-01-04"
    assert case["dates"] == ["2025-01-02", "2025-01-03", "2025-01-04"]
    assert case["risk_7d"] == [None, .3, .9]
    assert case["repair_dates"] == ["2025-01-04"]
    assert case["expected"] == [2., 2., 2.]
    assert case["unit"] == "mm/s"


def test_case_searches_later_high_risk_dates_when_asset_peak_precedes_repair(tmp_path):
    write_summary(tmp_path / "cv_summary.json")
    pd.DataFrame({
        "asset_id": ["A"] * 10,
        "date": pd.date_range("2025-01-01", periods=10).strftime("%Y-%m-%d"),
        "risk_7d": [.1, .99, .1, .1, .1, .1, .1, .1, .1, .8],
        "days_since_repair": [8, 9, 0, 1, 2, 3, 4, 5, 6, 7],
        "vibration_mean_mm_s": [float(x) for x in range(2, 12)],
        "exp__vibration_mean_mm_s": [2.] * 10,
    }).to_parquet(tmp_path / "ui_bundle.parquet", index=False)
    case = module().load_pitch_data(tmp_path)["case"]
    assert case["asset_id"] == "A"
    assert case["selected_date"] == "2025-01-10"
    assert case["selected_risk_7d"] == .8
    assert case["repair_dates"] == ["2025-01-03"]
    assert len(case["dates"]) == 10


def test_case_extends_history_to_real_past_repair_without_using_future_rows(tmp_path):
    write_summary(tmp_path / "cv_summary.json")
    dates = pd.date_range("2025-01-01", "2025-03-03")
    pd.DataFrame({
        "asset_id": ["A"] * len(dates),
        "date": dates.strftime("%Y-%m-%d"),
        "risk_7d": [.1] * 59 + [.9, .2, .1],
        "days_since_repair": list(range(8, 22)) + list(range(48)),
        "vibration_mean_mm_s": [2. + .1 * index for index in range(len(dates))],
        "exp__vibration_mean_mm_s": [2.] * len(dates),
    }).to_parquet(tmp_path / "ui_bundle.parquet", index=False)
    case = module().load_pitch_data(tmp_path)["case"]
    assert case["selected_date"] == "2025-03-01"
    assert case["repair_dates"] == ["2025-01-15"]
    assert case["window_days"] > 35
    assert case["window_start"] == "2025-01-13"
    assert case["dates"][0] == "2025-01-13"
    assert case["dates"][-1] == "2025-03-01"
    assert max(case["dates"]) <= case["selected_date"]


def test_small_fixture_writes_four_300dpi_pngs_and_honest_manifest(tmp_path):
    from PIL import Image

    art = tmp_path / "artifacts"
    write_summary(art / "cv_summary.json")
    pd.DataFrame({"asset_id": ["A", "A"], "date": ["2025-01-01", "2025-01-02"],
                  "risk_7d": [.4, .8], "vibration_mean_mm_s": [2., 4.],
                  "exp__vibration_mean_mm_s": [1., 1.], "days_since_repair": [0, 1]}).to_parquet(art / "ui_bundle.parquet", index=False)
    out = tmp_path / "charts"
    result = module().make_charts(art, out)
    assert {p.name for p in out.glob("*.png")} == {
        "01_metric_progression.png", "02_generalization_unseen.png",
        "03_per_fault_f1.png", "04_case_study_actual_vs_norm.png",
    }
    for path in out.glob("*.png"):
        with Image.open(path) as png:
            assert png.width >= 3000
            assert png.info["dpi"][0] == pytest.approx(300, abs=1)
    manifest = json.loads((out / "chart_manifest.json").read_text(encoding="utf-8"))
    assert manifest["v4_status"] == "pending"
    assert manifest["case"]["asset_id"] == "A"
    assert manifest["missing"]
    assert result["chart_files"] == manifest["chart_files"]
