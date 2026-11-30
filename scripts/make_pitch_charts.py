"""Render four pitch figures from saved, derived artifacts without running models.

    python scripts/make_pitch_charts.py --artifacts-dir artifacts --out-dir docs/charts

No raw input dataset or model bundle is opened. Missing measurements are N/A;
legacy pooled-label model selection is explicitly separated from audited OOF.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAULT_CLASSES = ["bearing_wear", "imbalance", "misalignment", "winding_overheat",
                 "lubrication_loss", "overload", "cavitation"]
FAULT_LABELS = ["Bearing wear", "Imbalance", "Misalignment", "Winding overheat",
                "Lubrication loss", "Overload", "Cavitation"]
SENSORS = {
    "vib_mean": ("vibration_mean_mm_s", "Mean vibration", "mm/s"),
    "bearing_temp_mean": ("bearing_temp_mean_c", "Bearing temperature", "°C"),
    "winding_temp_mean": ("winding_temp_mean_c", "Winding temperature", "°C"),
    "vib_hf": ("vibration_high_mm_s", "High-frequency vibration", "mm/s"),
    "vib_1x": ("vibration_1x_mm_s", "Vibration 1X", "mm/s"),
    "vib_2x": ("vibration_2x_mm_s", "Vibration 2X", "mm/s"),
    "vib_max": ("vibration_max_mm_s", "Peak vibration", "mm/s"),
    "bearing_temp_max": ("bearing_temp_max_c", "Peak bearing temperature", "°C"),
    "winding_temp_max": ("winding_temp_max_c", "Peak winding temperature", "°C"),
    "coupling_temp": ("coupling_temp_c", "Coupling temperature", "°C"),
    "current": ("current_a", "Motor current", "A"),
    "pressure": ("pressure_bar", "Pump pressure", "bar"),
    "flow": ("flow_m3_h", "Pump flow", "m³/h"),
}
COLORS = {"navy": "#18324C", "teal": "#087F8C", "amber": "#C77B14",
          "red": "#C4483D", "green": "#338568", "muted": "#617487", "grid": "#DCE4EC"}
CHART_FILES = ["01_metric_progression.png", "02_generalization_unseen.png",
               "03_per_fault_f1.png", "04_case_study_actual_vs_norm.png"]


def _score(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) and 0 <= result <= 1 else None


def _read_json(path, data):
    if not path.is_file():
        return {}
    try:
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(result, dict):
            raise ValueError("expected a JSON object")
    except (OSError, ValueError) as error:
        data["missing"].append(f"Unreadable {path}: {error}")
        return {}
    data["sources"].append(str(path.resolve()))
    return result


def _scope(summary, label):
    if summary.get("oof_protocol") in {
        "leave_one_fold_out_all_postprocessing_choices",
        "strictly_causal_4fold_temporal_unseen_v5_grand",
        "strictly_causal_4fold_temporal_unseen_v6_grand",
    }:
        return "Reported LOFO/causal OOF postprocessing protocol; see provenance audit"
    if label in {"V2", "V3"}:
        return "Legacy OOF; pooled-label postprocessing selection (optimistic)"
    if label == "V1":
        return "Legacy OOF; independent postprocessing audit unavailable"
    return "Saved metrics; validation protocol unverified"


def _legacy_baseline(artifacts_dir, data):
    """Read an explicitly recorded historical baseline, never score train data."""
    readme = artifacts_dir.parent / "README.md"
    if not readme.is_file():
        return {}
    text = readme.read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        if "baseline" not in line.lower() or "train.csv" not in line or not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 5:
            continue
        ap = re.fullmatch(r"[`* ]*([01]\.\d+)[`* ]*", cells[1])
        f1 = re.fullmatch(r"[`* ]*([01]\.\d+)[`* ]*", cells[-1])
        if ap and f1:
            data["sources"].append(str(readme.resolve()))
            return {"ap": _score(ap[1]), "macro_f1_fault_only": _score(f1[1]),
                    "scope": "README historical train-set report; NOT comparable OOF",
                    "source": str(readme.resolve())}
    return {}


def _fault_rows(summary, path, data):
    report = summary.get("error_analysis", {})
    rows = report.get("fault_only_per_class", {})
    source = f"{path}#error_analysis.fault_only_per_class"
    if not all(_score(rows.get(c, {}).get("f1")) is not None for c in FAULT_CLASSES):
        # These are saved, labeled OOF predictions, never the raw training CSV.
        oof = next((p for p in [path.with_name("oof_predictions.parquet"),
                                path.with_name("oof_predictions.csv")] if p.is_file()), None)
        try:
            from src.error_analysis import load_analysis

            if oof is not None:
                report = load_analysis(path, oof_path=oof, fault_classes=FAULT_CLASSES,
                                       healthy_label=summary.get("healthy_label", "healthy"),
                                       macro_f1_mode="fault_only")
                rows = report.get("fault_only_per_class", {})
                source = str(oof.resolve()) + "#src.error_analysis.load_analysis(fault_only)"
                data["sources"].append(str(oof.resolve()))
            elif "confusion_matrix" in report or "confusion_matrix" in summary:
                report = load_analysis(path, fault_classes=FAULT_CLASSES, macro_f1_mode="fault_only")
                rows = report.get("fault_only_per_class", {})
                source = f"{path}#confusion_matrix via src.error_analysis"
        except (ValueError, OSError, ImportError, KeyError) as error:
            data["missing"].append(f"Per-class OOF recovery unavailable: {error}")
    result = []
    for fault in FAULT_CLASSES:
        row = rows.get(fault, {})
        value = _score(row.get("f1"))
        support = row.get("support")
        result.append({"class": fault, "f1": value,
                       "support": int(support) if isinstance(support, (int, float)) and np.isfinite(support) and support >= 0 else None})
        if value is None:
            data["missing"].append(f"Fault-only F1 unavailable: {fault}")
    return result, source


def _case_study(artifacts_dir, data):
    path = artifacts_dir / "ui_bundle.parquet"
    if not path.is_file():
        data["missing"].append(f"Case study unavailable: {path} missing")
        return None
    try:
        ui = pd.read_parquet(path)
        data["sources"].append(str(path.resolve()))
        required = {"asset_id", "date", "risk_7d"}
        if not required.issubset(ui.columns):
            raise ValueError(f"UI cache needs {sorted(required)}")
        ui["asset_id"] = ui["asset_id"].astype(str)
        ui["date"] = pd.to_datetime(ui["date"], errors="coerce").dt.normalize()
        ui["risk_7d"] = pd.to_numeric(ui["risk_7d"], errors="coerce")
        ui = ui.dropna(subset=["date"])
        valid = ui["risk_7d"].between(0, 1)
        ranked = ui.loc[valid].sort_values(["risk_7d", "asset_id", "date"], ascending=[False, True, False])
        if ranked.empty:
            raise ValueError("no finite saved risk probabilities")
        # A peak can precede a repair. Retain later high-risk dates so their
        # causal windows can reveal actual repair context for the same asset.
        high = ranked[ranked["risk_7d"] >= .65]
        candidates = high if not high.empty else ranked
        hist = pd.DataFrame()
        hist_path = artifacts_dir / "ui_history_tail.parquet"
        if hist_path.is_file():
            hist = pd.read_parquet(hist_path)
            data["sources"].append(str(hist_path.resolve()))
            if {"asset_id", "date"}.issubset(hist.columns):
                hist["asset_id"] = hist["asset_id"].astype(str)
                hist["date"] = pd.to_datetime(hist["date"], errors="coerce").dt.normalize()
            else:
                hist = pd.DataFrame()
                data["missing"].append("History tail lacks asset_id/date; omitted")
        schema = _read_json(artifacts_dir / "ui_schema.json", data)
        mapping = schema.get("mapping", {})
        dsr = mapping.get("days_since_repair", "days_since_repair")
        chosen = None
        best = None
        asset_cache = {}
        examined = 0
        for _, candidate in candidates.iterrows():
            asset = candidate["asset_id"]
            end = candidate["date"]
            examined += 1
            if asset not in asset_cache:
                # Sort/join and numeric conversion once per asset. Each date
                # below slices this cache strictly at or before its forecast.
                asset_ui = ui[ui["asset_id"] == asset].copy()
                pieces = [asset_ui]
                if not hist.empty:
                    pieces.insert(0, hist[(hist["asset_id"] == asset) & (hist["date"] < asset_ui["date"].min())])
                full = pd.concat(pieces, ignore_index=True).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
                repair = pd.Series(False, index=full.index)
                if dsr in full:
                    days = pd.to_numeric(full[dsr], errors="coerce")
                    repair = days.eq(0) | (days.notna() & days.shift().notna() & days.lt(days.shift()))
                cached_sensors = []
                for role, (default, name, unit) in SENSORS.items():
                    column = mapping.get(role, default)
                    expected = "exp__" + column
                    if column not in full or expected not in full:
                        continue
                    actual = pd.to_numeric(full[column], errors="coerce")
                    norm = pd.to_numeric(full[expected], errors="coerce")
                    paired = actual.notna() & norm.notna() & np.isfinite(actual) & np.isfinite(norm)
                    cached_sensors.append((column, name, unit, actual, norm, paired))
                asset_cache[asset] = (full, repair, cached_sensors, full.loc[repair, "date"])
            full, repair, cached_sensors, reset_dates = asset_cache[asset]
            window_start = end - pd.Timedelta(days=34)
            window_mode = "default_35_days"
            # The UI uses 35 days; the pitch case can extend its historical
            # display to show a real earlier repair. Never borrow future rows
            # or create a repair marker just to populate the figure.
            oldest_allowed = end - pd.Timedelta(days=89)
            past_resets = reset_dates[reset_dates.between(oldest_allowed, end)]
            if not past_resets.empty and not past_resets.ge(window_start).any():
                window_start = max(past_resets.iloc[-1] - pd.Timedelta(days=2), oldest_allowed, full["date"].min())
                window_mode = "extended_to_observed_past_repair"
            window_days = int((end - window_start).days + 1)
            start = int(full["date"].searchsorted(window_start, side="left"))
            stop = int(full["date"].searchsorted(end, side="right"))
            series = full.iloc[start:stop]
            repairs = series.loc[repair.iloc[start:stop], "date"].dt.strftime("%Y-%m-%d").tolist()
            sensors = []
            for column, name, unit, cached_actual, cached_norm, cached_paired in cached_sensors:
                actual, norm = cached_actual.iloc[start:stop], cached_norm.iloc[start:stop]
                paired = cached_paired.iloc[start:stop]
                if not paired.any() or not paired.iloc[-1]:
                    continue
                zcol = "z__" + column
                last_z = _finite(series.iloc[-1].get(zcol))
                deviation = abs(last_z) if last_z is not None else abs(actual.iloc[-1] - norm.iloc[-1]) / max(abs(norm.iloc[-1]), 1e-6)
                sensors.append((int(paired.sum()), float(deviation), column, name, unit, actual, norm))
            if not sensors:
                continue
            # Prefer sufficiently observed sensors, then strongest saved deviation.
            sensor = max(sensors, key=lambda item: (item[0] >= 7, item[1], item[0]))
            rank = (sensor[0] >= 7, bool(repairs), float(candidate["risk_7d"]))
            if best is None or rank > best:
                best = rank
                chosen = {"asset_id": asset, "selected_date": end.strftime("%Y-%m-%d"),
                          "selected_risk_7d": float(candidate["risk_7d"]),
                          "window_start": window_start.strftime("%Y-%m-%d"),
                          "window_days": window_days, "window_mode": window_mode,
                          "observed_dates": len(series),
                          "sensor_column": sensor[2], "sensor_name": sensor[3], "unit": sensor[4],
                          "dates": series["date"].dt.strftime("%Y-%m-%d").tolist(),
                          "actual": [_finite(x) for x in sensor[5]],
                          "expected": [_finite(x) for x in sensor[6]],
                          "risk_7d": [_score(x) for x in series["risk_7d"]],
                          "repair_dates": repairs,
                          "selection": "All risk>=65% observation dates eligible; prefer >=7 paired readings, then real repair context, then highest risk. Default 35-day display extends causally to nearest saved repair, maximum 90 days, with up to 2 pre-reset days."}
            # Candidates are ordered by decreasing risk. An observed repair
            # plus >=7 paired readings is the best possible context; lower-risk
            # dates cannot outrank this case, so further scanning is unnecessary.
            if best[:2] == (True, True):
                break
        data["case_candidate_audit"] = {
            "candidate_dates": len(candidates), "examined_dates": examined,
            "assets_cached": len(asset_cache), "risk_threshold": .65,
            "default_window_days": 35, "max_window_days": 90,
            "high_risk_repair_case_with_7_paired_readings_found": bool(best and best[:2] == (True, True) and not high.empty),
            "all_candidates_examined": examined == len(candidates),
        }
        if chosen is None:
            raise ValueError("no asset has both measured and saved expected sensor values")
        if not chosen["repair_dates"]:
            data["missing"].append(f"Case study: no observed repair reset in the selected {chosen['window_days']}-day window; no eligible repair case found within 90 days")
        if any(value is None for value in chosen["risk_7d"]):
            data["missing"].append("Case study: some historical dates have no saved risk; plotted as gaps")
        if chosen["selected_risk_7d"] < .65:
            data["missing"].append("No asset has risk >=65%; showing highest available saved risk")
        return chosen
    except (OSError, ValueError, ImportError, KeyError) as error:
        data["missing"].append(f"Case study unavailable: {error}")
        return None


def _finite(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def load_pitch_data(artifacts_dir):
    """Collect traceable plotting values; missing entries stay None."""
    artifacts_dir = Path(artifacts_dir).resolve()
    data = {"artifacts_dir": str(artifacts_dir), "sources": [], "missing": [], "versions": [],
            "v4_status": "pending", "metric_definition": "AP as reported in each source (see scope); macro-F1 across seven classes on true fault rows only"}
    versions = [("Official baseline", artifacts_dir / "official_baseline" / "cv_summary.json"),
                ("V1", artifacts_dir / "v1_backup" / "cv_summary.json"),
                ("V2", artifacts_dir / "v2_backup" / "cv_summary.json"),
                ("V3", artifacts_dir / "v3_backup" / "cv_summary.json")]
    if (artifacts_dir / "v4_max" / "cv_summary.json").is_file():
        versions.append(("V4", artifacts_dir / "v4_max" / "cv_summary.json"))
        data["v4_status"] = "available"
    else:
        data["missing"].append("V4 pending: v4_max/cv_summary.json not present; no V4 score plotted")
    if (artifacts_dir / "v5_ultra" / "cv_summary.json").is_file():
        versions.append(("V5", artifacts_dir / "v5_ultra" / "cv_summary.json"))
        data["v5_status"] = "available"
    if (artifacts_dir / "v6_spec" / "cv_summary.json").is_file():
        versions.append(("V6", artifacts_dir / "v6_spec" / "cv_summary.json"))
        data["v6_status"] = "available"
    loaded = []
    for label, path in versions:
        summary = _read_json(path, data)
        metrics = summary.get("oof_metrics", {})
        f1 = _score(metrics.get("macro_f1_fault_only"))
        if f1 is None and summary.get("macro_f1_mode") == "fault_only":
            f1 = _score(metrics.get("macro_f1"))
        entry = {"label": label, "source": str(path), "ap": _score(metrics.get("ap")),
                 "macro_f1_fault_only": f1, "scope": _scope(summary, label) if summary else "Not available"}
        if label == "Official baseline" and not summary:
            entry.update(_legacy_baseline(artifacts_dir, data))
        for key in ("ap", "macro_f1_fault_only"):
            if entry[key] is None:
                data["missing"].append(f"{label}: {key} unavailable")
        data["versions"].append(entry)
        if summary:
            loaded.append((summary, path, label))
    current_path = artifacts_dir / "cv_summary.json"
    current = _read_json(current_path, data)
    v6 = next((record for record in loaded if record[2] == "V6"), None)
    v5 = next((record for record in loaded if record[2] == "V5"), None)
    v4 = next((record for record in loaded if record[2] == "V4"), None)
    diagnostic = v6 or v5 or v4 or ((current, current_path, "Current saved model") if current else (loaded[-1] if loaded else ({}, current_path, "Unavailable")))
    summary, path, label = diagnostic
    data["diagnostic_source"] = str(path)
    data["diagnostic_label"] = label
    data["diagnostic_scope"] = _scope(summary, label)
    data["families"] = [{"name": name, "ap_known": _score(values.get("ap_known")),
                         "ap_unseen": _score(values.get("ap_unseen"))}
                        for name, values in summary.get("family_metrics", {}).items() if isinstance(values, dict)]
    for family in data["families"]:
        for key in ("ap_known", "ap_unseen"):
            if family[key] is None:
                data["missing"].append(f"{family['name']}: {key} unavailable")
    if not data["families"]:
        data["missing"].append("Per-family known/unseen AP unavailable; ensemble scores cannot replace it")
    data["per_fault"], data["per_fault_source"] = _fault_rows(summary, path, data)
    data["case"] = _case_study(artifacts_dir, data)
    data["sources"] = list(dict.fromkeys(data["sources"]))
    return data


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 16,
                         "axes.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": COLORS["grid"], "axes.labelcolor": COLORS["navy"],
                         "text.color": COLORS["navy"], "xtick.color": COLORS["muted"],
                         "ytick.color": COLORS["muted"], "figure.facecolor": "white",
                         "savefig.facecolor": "white", "grid.color": COLORS["grid"],
                         "grid.linewidth": .7, "legend.frameon": False})


def _finish(fig, path, title, subtitle, footer):
    fig.suptitle(title, x=.065, y=.98, ha="left", fontsize=21, fontweight="bold")
    fig.text(.065, .925, subtitle, ha="left", fontsize=11, color=COLORS["muted"])
    fig.text(.065, .025, footer, ha="left", va="bottom", fontsize=9, color=COLORS["muted"], linespacing=1.5)
    fig.savefig(path, dpi=300, metadata={"Title": title, "Software": "LeafGuard artifact-only chart generator"})
    plt.close(fig)


def _progression(data, path):
    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.subplots_adjust(left=.09, right=.98, top=.85, bottom=.26)
    x = np.arange(len(data["versions"]))
    for offset, key, label, color in [(-.19, "ap", "Average precision (risk)", COLORS["teal"]),
                                      (.19, "macro_f1_fault_only", "Macro-F1 (true fault rows)", COLORS["amber"])]:
        for index, version in enumerate(data["versions"]):
            value = version[key]
            if value is None:
                ax.text(index + offset, .035, "N/A", ha="center", va="bottom", fontsize=10, rotation=90, color=COLORS["muted"])
            else:
                legacy = version["label"] == "Official baseline"
                ax.bar(index + offset, value, width=.34, color=color, alpha=.55 if legacy else 1,
                       hatch="///" if legacy else None, edgecolor="white", zorder=3)
                ax.text(index + offset, value + .025, f"{value:.4f}", ha="center", fontsize=11, fontweight="bold")
    labels = [v["label"].replace("Official baseline", "Official baseline*\nHistorical train report") for v in data["versions"]]
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.1), ylabel="Score (0–1)")
    ax.yaxis.grid(True, zorder=0)
    ax.legend(handles=[Line2D([0], [0], color=COLORS["teal"], lw=9, label="Average precision (risk)"),
                       Line2D([0], [0], color=COLORS["amber"], lw=9, label="Macro-F1 (true fault rows)")], loc="upper left", ncol=2, bbox_to_anchor=(0, -.16))
    pending = "V4 pending — no score available." if data["v4_status"] == "pending" else "V4 values read from saved summary; audit its protocol separately."
    _finish(fig, path, "Model development · saved metric progression", "Historical snapshots; different validation scopes are not a controlled benchmark.",
            "* Baseline: historical README train-set report when no baseline artifact exists; not comparable OOF.\n"
            "V2/V3 used pooled-label postprocessing (optimistic); V1 has no independent postprocessing audit.\n" + pending)


def _generalization(data, path):
    families = data["families"]
    fig, ax = plt.subplots(figsize=(12, max(7.5, 3.5 + len(families) * .42)))
    fig.subplots_adjust(left=.27, right=.95, top=.84, bottom=.21)
    if families:
        for index, family in enumerate(families):
            known, unseen = family["ap_known"], family["ap_unseen"]
            if known is not None and unseen is not None:
                ax.plot([known, unseen], [index, index], color=COLORS["grid"], lw=4, zorder=1)
            for value, shift, color, marker in [(known, -.16, COLORS["navy"], "o"), (unseen, .24, COLORS["teal"], "D")]:
                if value is not None:
                    ax.scatter([value], [index], s=65, marker=marker, color=color, zorder=3)
                    ax.text(value, index + shift, f"{value:.4f}", va="bottom" if shift < 0 else "top", ha="center", fontsize=9, color=color)
                else:
                    ax.text(.02, index + shift, "N/A", fontsize=9, color=color)
        ax.set(yticks=np.arange(len(families)), yticklabels=[f["name"].removeprefix("risk_").replace("_", " ") for f in families])
        ax.set_ylim(len(families) - .35, -.6)
    else:
        ax.text(.5, .5, "Per-family AP unavailable\nAn ensemble score does not identify its family scores.", transform=ax.transAxes, ha="center", va="center")
        ax.set_yticks([])
    ax.set_xlim(0, 1.03)
    ax.set_xlabel("Average precision (AP, 0–1)")
    ax.xaxis.grid(True)
    ax.legend(handles=[Line2D([0], [0], marker="o", color=COLORS["navy"], lw=0, markersize=8, label="Known assets (~80%)"),
                       Line2D([0], [0], marker="D", color=COLORS["teal"], lw=0, markersize=8, label="Unseen assets (~20%)")], loc="upper left", bbox_to_anchor=(0, -.11), ncol=2)
    _finish(fig, path, "Generalization · known versus unseen assets", f"{data['diagnostic_label']} · each row is one saved risk model family.",
            f"Source: {Path(data['diagnostic_source']).parent.name}/cv_summary.json → family_metrics. Missing values remain N/A.\n"
            "CV-held-out assets approximate Workshop_5; these are not hidden-test labels. Saved diagnostics retain selection bias.")


def _per_fault(data, path):
    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.subplots_adjust(left=.24, right=.94, top=.84, bottom=.20)
    for index, row in enumerate(data["per_fault"]):
        value = row["f1"]
        if value is None:
            ax.text(.025, index, "N/A — no matching fault-only diagnostics", va="center", fontsize=11, color=COLORS["muted"])
        else:
            ax.barh(index, value, height=.56, color=COLORS["teal"], zorder=3)
            support = f"   n={row['support']}" if row["support"] is not None else "   n=N/A"
            ax.text(value + .015, index, f"{value:.4f}" + support, va="center", fontsize=11)
    ax.set(yticks=range(7), yticklabels=FAULT_LABELS, xlim=(0, 1.28), xlabel="Per-class F1 (0–1)")
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.invert_yaxis()
    ax.xaxis.grid(True)
    _finish(fig, path, "Fault classification · all seven classes", f"{data['diagnostic_label']} · evaluated only on rows with a true fault; healthy rows excluded.",
            "Source: matching fault_only_per_class, confusion matrix, or labeled OOF via src.error_analysis; n = true class support.\n"
            "Fault-only F1 does not measure healthy false alarms. Legacy pooled-label selection can make these scores optimistic.")


def _case(data, path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    fig.subplots_adjust(left=.10, right=.97, top=.84, bottom=.22, hspace=.18)
    case = data["case"]
    if case is None:
        for ax in axes:
            ax.text(.5, .5, "Unavailable: saved sensor actual/norm and risk history required", transform=ax.transAxes, ha="center", va="center")
        _finish(fig, path, "Case study · actual versus expected sensor values", "No source values have been synthesized.", "Supply derived ui_bundle.parquet with a real sensor, exp__sensor, date, asset_id and risk_7d.")
        return
    end = pd.Timestamp(case["selected_date"])
    dates = pd.date_range(pd.Timestamp(case["window_start"]), end)
    series = pd.DataFrame({"date": pd.to_datetime(case["dates"]), "actual": case["actual"],
                           "expected": case["expected"], "risk_7d": case["risk_7d"]}).set_index("date").reindex(dates)
    top, bottom = axes
    top.plot(dates, series["expected"], "--", lw=2.2, color=COLORS["teal"], label="Expected at operating conditions")
    top.plot(dates, series["actual"], lw=2.5, color=COLORS["red"], label="Measured actual")
    top.fill_between(dates, series["actual"].to_numpy(dtype=float), series["expected"].to_numpy(dtype=float), color=COLORS["red"], alpha=.09)
    top.set_ylabel(f"{case['sensor_name']} ({case['unit']})")
    for repair in case["repair_dates"]:
        for ax in axes:
            ax.axvline(pd.Timestamp(repair), color=COLORS["green"], ls=":", lw=1.8, alpha=.85)
    if case["repair_dates"]:
        top.plot([], [], ":", color=COLORS["green"], lw=2, label="Observed repair counter reset")
    top.legend(loc="upper left", fontsize=10)
    bottom.plot(dates, 100 * series["risk_7d"], marker="o", markersize=3, lw=2.1, color=COLORS["navy"], label="Saved seven-day failure risk")
    bottom.set(ylim=(-3, 103), ylabel="Risk 7d (%)", xlabel="Observation date · historical trajectory")
    bottom.set_xlim(dates[0], dates[-1])
    bottom.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=8))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    for ax in axes:
        ax.yaxis.grid(True)
    repairs_note = f"{len(case['repair_dates'])} real repair reset(s) shown." if case["repair_dates"] else "No observed repair reset in this window."
    _finish(fig, path, f"Real asset {case['asset_id']} · sensor deviation and risk", f"As of {case['selected_date']} · saved risk {case['selected_risk_7d']:.1%} · {case['window_days']} calendar days of past context.",
            f"Derived UI cache; expected values are model estimates, not a safety limit. {repairs_note}\n"
            "The 35-day display extends to an observed past repair when needed (maximum 90 days); no observations after the selected date are used.\n"
            "Risk 7d is a forecast horizon evaluated at each historical date, not seven future points. Missing predictions remain gaps.")


def make_charts(artifacts_dir="artifacts", out_dir="docs/charts"):
    """Write exactly four PNGs plus a source/missing-data manifest."""
    data = load_pitch_data(artifacts_dir)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    _style()
    for plot, name in zip([_progression, _generalization, _per_fault, _case], CHART_FILES):
        plot(data, output / name)
    manifest = {**data, "generated_utc": datetime.now(timezone.utc).isoformat(), "dpi": 300,
                "chart_files": CHART_FILES,
                "source_sha256": {source: hashlib.sha256(Path(source).read_bytes()).hexdigest() for source in data["sources"]}}
    (output / "chart_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "charts")
    args = parser.parse_args()
    result = make_charts(args.artifacts_dir, args.out_dir)
    print(f"Saved 4 charts at 300 DPI to {args.out_dir}; V4: {result['v4_status']}.")
    print(f"Source and missing-data details: {args.out_dir / 'chart_manifest.json'}")


if __name__ == "__main__":
    main()
