"""Per-class OOF diagnostics and directional confusion pairs.

Usage:
    python -m src.error_analysis
    python -m src.error_analysis --oof artifacts/oof_predictions.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.utils import load_json
from src.validation import evaluate_predictions


FOCUS_PAIRS = (("bearing_wear", "lubrication_loss"), ("imbalance", "misalignment"))


def _class_report(matrix: np.ndarray, labels: list[str]) -> dict[str, dict[str, float | int]]:
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    correct = matrix.diagonal()
    precision = np.divide(correct, predicted, out=np.zeros(len(labels)), where=predicted > 0)
    recall = np.divide(correct, support, out=np.zeros(len(labels)), where=support > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros(len(labels)), where=denominator > 0)
    return {
        label: {"precision": float(precision[index]), "recall": float(recall[index]), "f1": float(f1[index]), "support": int(support[index])}
        for index, label in enumerate(labels)
    }


def _analyze_matrix(
    matrix: np.ndarray,
    labels: list[str],
    fault_classes: list[str],
    healthy_label: str,
    macro_f1_mode: str,
) -> dict[str, Any]:
    matrix = np.asarray(matrix, dtype=float)
    if macro_f1_mode not in {"fault_only", "all_rows"}:
        raise ValueError("macro_f1_mode must be fault_only or all_rows.")
    if not labels or len(set(labels)) != len(labels) or matrix.shape != (len(labels), len(labels)):
        raise ValueError("Confusion matrix must be square with unique, ordered labels.")
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix != np.floor(matrix)).any():
        raise ValueError("Confusion matrix must contain finite, nonnegative integer counts.")
    if not fault_classes or not set(fault_classes).issubset(labels) or healthy_label in fault_classes:
        raise ValueError("Fault classes must be nonempty, exclude healthy, and occur in matrix labels.")
    per_class = _class_report(matrix, labels)
    fault_matrix = matrix.copy()
    if healthy_label in labels:
        fault_matrix[labels.index(healthy_label)] = 0
    fault_only = _class_report(fault_matrix, labels)
    all_f1 = float(np.mean([per_class[label]["f1"] for label in fault_classes]))
    fault_f1 = float(np.mean([fault_only[label]["f1"] for label in fault_classes]))
    pairs = [
        {"true": true_label, "predicted": predicted_label, "count": int(matrix[row, column]),
         "rate": float(matrix[row, column] / matrix[row].sum())}
        for row, true_label in enumerate(labels)
        for column, predicted_label in enumerate(labels)
        if row != column and matrix[row, column] > 0
    ]
    pairs.sort(key=lambda pair: (-pair["count"], pair["true"], pair["predicted"]))
    focus = []
    for first, second in FOCUS_PAIRS:
        available = first in labels and second in labels
        focus.append({
            "classes": [first, second], "available": available,
            "forward": int(matrix[labels.index(first), labels.index(second)]) if available else 0,
            "reverse": int(matrix[labels.index(second), labels.index(first)]) if available else 0,
        })
    return {
        "healthy_label": healthy_label, "fault_classes": fault_classes, "macro_f1_mode": macro_f1_mode,
        "metrics": {"macro_f1": fault_f1 if macro_f1_mode == "fault_only" else all_f1,
                    "macro_f1_fault_only": fault_f1, "macro_f1_all_rows": all_f1,
                    "n_rows": int(matrix.sum()), "n_faults": int(fault_matrix.sum())},
        "per_class": per_class, "fault_only_per_class": fault_only,
        "confusion_matrix": {"labels": labels, "counts": matrix.astype(int).tolist()},
        "confusion_pairs": pairs, "focus_pairs": focus,
    }


def analyze_oof(
    frame: pd.DataFrame,
    fault_classes: list[str] | None = None,
    healthy_label: str = "healthy",
    macro_f1_mode: str = "fault_only",
    target_col: str = "y_true",
    prediction_col: str = "fault_type",
) -> dict[str, Any]:
    """Analyze labeled OOF rows, retaining healthy false positives in all-row precision."""
    required = [target_col, prediction_col]
    if any(column not in frame for column in required):
        raise ValueError(f"OOF predictions require columns {required}; predictions alone cannot establish errors.")
    if frame.empty or frame[required].isna().any().any():
        raise ValueError("OOF labels must be nonempty and contain no missing values.")
    truth = frame[target_col].astype(str).to_numpy()
    predicted = frame[prediction_col].astype(str).to_numpy()
    observed = set(truth) | set(predicted)
    classes = list(fault_classes) if fault_classes is not None else sorted(observed - {healthy_label})
    labels = [healthy_label] + classes
    if len(set(labels)) != len(labels) or not observed.issubset(labels):
        raise ValueError("Configured class labels must be unique and cover all OOF labels.")
    report = _analyze_matrix(confusion_matrix(truth, predicted, labels=labels), labels, classes, healthy_label, macro_f1_mode)
    if "risk_7d" in frame:
        risk = pd.to_numeric(frame["risk_7d"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(risk).all() or ((risk < 0) | (risk > 1)).any():
            raise ValueError("OOF risk_7d must contain finite probabilities in [0, 1].")
        unseen = None
        if "is_unseen" in frame:
            unseen_values = frame["is_unseen"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
            if unseen_values.isna().any():
                raise ValueError("OOF is_unseen must contain booleans or 0/1.")
            unseen = unseen_values.to_numpy(dtype=bool)
        report["metrics"].update(evaluate_predictions(truth, risk, predicted, classes, healthy_label, macro_f1_mode, unseen))
    return report


def load_analysis(
    summary_path: str | Path = "artifacts/cv_summary.json",
    oof_path: str | Path | None = None,
    fault_classes: list[str] | None = None,
    healthy_label: str | None = None,
    macro_f1_mode: str | None = None,
    target_col: str = "y_true",
    prediction_col: str = "fault_type",
) -> dict[str, Any]:
    """Load detailed summaries or labeled OOF CSV/parquet; never infer errors from scalar scores."""
    summary_path = Path(summary_path)
    summary = load_json(summary_path) if oof_path is None and summary_path.exists() else {}
    if oof_path is None and "error_analysis" in summary:
        summary = summary["error_analysis"]
        if fault_classes is None and healthy_label is None and macro_f1_mode is None:
            return summary
    classes = fault_classes if fault_classes is not None else summary.get("fault_classes")
    healthy = healthy_label or summary.get("healthy_label", "healthy")
    mode = macro_f1_mode or summary.get("macro_f1_mode", "fault_only")
    if oof_path is None and "confusion_matrix" in summary:
        matrix = summary["confusion_matrix"]
        labels = matrix["labels"]
        classes = classes if classes is not None else [label for label in labels if label != healthy]
        report = _analyze_matrix(matrix["counts"], labels, classes, healthy, mode)
        if healthy == summary.get("healthy_label", "healthy"):
            report["metrics"].update({key: value for key, value in summary.get("metrics", {}).items() if key.startswith("ap")})
        return report
    if oof_path is None:
        oof_path = next((path for path in (summary_path.with_name("oof_predictions.csv"), summary_path.with_name("oof_predictions.parquet")) if path.exists()), None)
    if oof_path is None:
        raise ValueError("Per-class errors cannot be recovered from aggregate CV scores. Supply labeled --oof predictions or rerun python -m src.train to export OOF diagnostics.")
    path = Path(oof_path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("OOF input must be a CSV or parquet file.")
    return analyze_oof(frame, classes, healthy, mode, target_col, prediction_col)


def print_analysis(report: dict[str, Any], top_pairs: int = 10) -> None:
    metrics = report["metrics"]
    if "ap" in metrics:
        print(f"AP: {metrics['ap']:.5f}")
    print(f"Macro-F1 ({report['macro_f1_mode']}): {metrics['macro_f1']:.5f}")
    for title, key in (("All rows (includes healthy false alarms)", "per_class"), ("True fault rows only", "fault_only_per_class")):
        print(f"\n{title}\n{'class':24} {'precision':>10} {'recall':>10} {'F1':>10} {'support':>9}")
        for label, values in report[key].items():
            if key == "fault_only_per_class" and label == report["healthy_label"]:
                continue
            print(f"{label:24} {values['precision']:10.4f} {values['recall']:10.4f} {values['f1']:10.4f} {values['support']:9d}")
    print("\nConfusion pairs (true -> predicted; fraction of true class):")
    for pair in report["confusion_pairs"][:max(0, top_pairs)]:
        print(f"  {pair['true']} -> {pair['predicted']}: {pair['count']} ({pair['rate']:.1%})")
    if not report["confusion_pairs"]:
        print("  None")
    print("\nPriority pairs (forward / reverse):")
    for pair in report["focus_pairs"]:
        first, second = pair["classes"]
        counts = f"{pair['forward']} / {pair['reverse']}" if pair["available"] else "class not present"
        print(f"  {first} <-> {second}: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="artifacts/cv_summary.json")
    parser.add_argument("--oof", help="Labeled OOF CSV or parquet; takes precedence over --summary")
    parser.add_argument("--target-col", default="y_true")
    parser.add_argument("--prediction-col", default="fault_type")
    parser.add_argument("--fault-classes", nargs="+")
    parser.add_argument("--healthy-label")
    parser.add_argument("--macro-f1-mode", choices=["fault_only", "all_rows"])
    parser.add_argument("--top-pairs", type=int, default=10)
    parser.add_argument('--out', help='Optional JSON report output path')
    args = parser.parse_args()
    try:
        report = load_analysis(args.summary, args.oof, args.fault_classes, args.healthy_label, args.macro_f1_mode, args.target_col, args.prediction_col)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print_analysis(report, args.top_pairs)
    if args.out:
        from src.utils import save_json
        save_json(report, args.out)


if __name__ == "__main__":
    main()
