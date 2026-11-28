from __future__ import annotations

import json

import pandas as pd
import pytest

from src.error_analysis import analyze_oof, load_analysis, print_analysis


@pytest.fixture
def oof_frame():
    return pd.DataFrame({
        "y_true": ["healthy", "bearing_wear", "bearing_wear", "lubrication_loss", "imbalance", "misalignment"],
        "fault_type": ["bearing_wear", "bearing_wear", "lubrication_loss", "bearing_wear", "misalignment", "misalignment"],
        "risk_7d": [0.1, 0.9, 0.8, 0.7, 0.6, 0.5],
    })


def test_metrics_include_false_alarms_and_both_confusion_directions(oof_frame, capsys):
    report = analyze_oof(oof_frame, fault_classes=["bearing_wear", "lubrication_loss", "imbalance", "misalignment", "cavitation"])
    bearing = report["per_class"]["bearing_wear"]
    assert bearing == pytest.approx({"precision": 1 / 3, "recall": 1 / 2, "f1": 0.4, "support": 2})
    assert report["fault_only_per_class"]["bearing_wear"]["precision"] == 0.5
    assert report["per_class"]["cavitation"]["f1"] == 0.0
    assert report["metrics"]["ap"] == 1.0
    assert report["metrics"]["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 5)
    assert report["focus_pairs"][0]["forward"] == 1
    assert report["focus_pairs"][0]["reverse"] == 1
    print_analysis(report)
    output = capsys.readouterr().out
    assert "precision" in output and "recall" in output
    assert "bearing_wear <-> lubrication_loss" in output
    assert "imbalance <-> misalignment" in output


def test_summary_and_oof_files_round_trip(oof_frame, tmp_path):
    expected = analyze_oof(oof_frame)
    summary_path = tmp_path / "cv_summary.json"
    summary_path.write_text(json.dumps({"error_analysis": expected}), encoding="utf-8")
    assert load_analysis(summary_path) == expected
    for extension in ("csv", "parquet"):
        oof_path = tmp_path / f"oof_predictions.{extension}"
        if extension == "csv":
            oof_frame.to_csv(oof_path, index=False)
        else:
            oof_frame.to_parquet(oof_path, index=False)
        assert load_analysis(oof_path=oof_path) == expected


def test_legacy_summary_requires_actual_oof_and_falls_back_to_sibling(oof_frame, tmp_path):
    summary_path = tmp_path / "cv_summary.json"
    summary_path.write_text(json.dumps({"oof_metrics": {"ap": 0.9}}), encoding="utf-8")
    with pytest.raises(ValueError, match="OOF"):
        load_analysis(summary_path)
    oof_frame.to_csv(tmp_path / "oof_predictions.csv", index=False)
    assert load_analysis(summary_path)["metrics"]["ap"] == 1.0


def test_labeled_confusion_matrix_reconstructs_metrics(oof_frame, tmp_path):
    expected = analyze_oof(oof_frame)
    summary_path = tmp_path / "cv_summary.json"
    summary_path.write_text(json.dumps({
        "confusion_matrix": expected["confusion_matrix"],
        "fault_classes": expected["fault_classes"],
    }), encoding="utf-8")
    result = load_analysis(summary_path)
    assert result["per_class"] == expected["per_class"]
    assert result["focus_pairs"] == expected["focus_pairs"]
    assert "ap" not in result["metrics"]


def test_summary_honors_requested_metric_mode(oof_frame, tmp_path):
    summary_path = tmp_path / "cv_summary.json"
    summary_path.write_text(json.dumps({"error_analysis": analyze_oof(oof_frame)}), encoding="utf-8")
    report = load_analysis(summary_path, macro_f1_mode="all_rows")
    assert report["macro_f1_mode"] == "all_rows"
    assert report["metrics"]["macro_f1"] == pytest.approx((0.4 + 2 / 3) / 4)
    assert report["metrics"]["ap"] == 1.0


@pytest.mark.parametrize("column,value", [("fault_type", None), ("risk_7d", float("nan")), ("risk_7d", 1.1)])
def test_invalid_oof_is_rejected(oof_frame, column, value):
    oof_frame.loc[0, column] = value
    with pytest.raises(ValueError):
        analyze_oof(oof_frame)


def test_prediction_only_files_are_not_mistaken_for_oof(oof_frame):
    with pytest.raises(ValueError, match="y_true"):
        analyze_oof(oof_frame.drop(columns="y_true"))
