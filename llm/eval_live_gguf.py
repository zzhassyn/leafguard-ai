"""Run actual native GGUF inference against the highest-risk distinct assets.

Writes metrics, anonymous sample IDs and one anonymized returned-answer example,
never source rows, fact JSON, prompts or raw generated candidates.
Numeric checks are not semantic quality tests.
Run: python -m llm.eval_live_gguf --sample-size 10
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import TYPE_CHECKING, Any

# Also support `python llm/eval_live_gguf.py` from any working directory.
_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from llm.guardrail import verify_numeric_grounding

if TYPE_CHECKING:
    import pandas as pd
    from llm.inference_local import LocalExplainerEngine
    from src.schema import ResolvedSchema

REPO_ROOT = _SCRIPT_ROOT

QUESTIONS = {"ru": "Какие датчики сильнее всего отклонились от нормы?",
             "kk": "Бригада нені тексеруі керек?"}


def select_high_risk_assets(rows: pd.DataFrame, sample_size: int = 10) -> pd.DataFrame:
    """Pick each asset's maximum-risk row, then the highest-risk assets."""
    import pandas as pd

    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    required = {"asset_id", "risk_7d"}
    if not required.issubset(rows.columns):
        raise ValueError("UI bundle requires asset_id and risk_7d")
    valid = rows.loc[rows["asset_id"].notna() & rows["risk_7d"].notna()].copy()
    valid["risk_7d"] = pd.to_numeric(valid["risk_7d"], errors="coerce")
    valid = valid.loc[valid["risk_7d"].between(0, 1)]
    ordered = valid.sort_values(["risk_7d", "asset_id"], ascending=[False, True], kind="stable")
    selected = ordered.drop_duplicates("asset_id").head(sample_size).reset_index(drop=True)
    if len(selected) != sample_size:
        raise ValueError(f"Need {sample_size} distinct valid assets; found {len(selected)}")
    return selected


def _language_text(response: dict[str, Any], language: str, chat: bool) -> str:
    if chat:
        return str(response["answer"])
    fields = ("summary", "short", "bullets", "fault_name", "urgency", "checklist")
    values = [response.get(f"{field}_{language}", "") for field in fields]
    return " ".join(" ".join(str(item) for item in value) if isinstance(value, list)
                    else str(value) for value in values)


def _public_status(engine: LocalExplainerEngine) -> dict[str, Any]:
    status = engine.status()
    # Runtime errors may contain a model path; keep the checked-in report portable.
    if status.get("load_error"):
        status["load_error"] = str(status["load_error"]).replace(str(REPO_ROOT), "<repo>")
    return status


def _rate(passed: int, checked: int) -> float | None:
    return round(passed / checked, 6) if checked else None


def _anonymize_example(text: str, fact: dict[str, Any]) -> str:
    for key, replacement in (("asset_id", "[агрегат]"), ("date", "[дата]")):
        value = str(fact.get(key, ""))
        if value:
            text = re.sub(r"(?<!\w)" + re.escape(value) + r"(?!\w)", replacement, text)
    workshop = str(fact.get("workshop", ""))
    if workshop:
        text = re.sub(r"(?i)(цех\w*|workshop)\s*" + re.escape(workshop) + r"(?!\w)",
                      r"\1 [цех]", text)
        if not workshop.isdigit():
            text = text.replace(workshop, "[цех]")
    return text


def evaluate_assets(engine: LocalExplainerEngine, rows: pd.DataFrame, schema: ResolvedSchema,
                    *, progress: bool = False) -> dict[str, Any]:
    """Evaluate already-selected rows with real fact construction and inference."""
    import pandas as pd
    from src.explain import build_fact_json

    before = _public_status(engine)
    samples = []
    all_calls = []
    example: dict[str, Any] = {"sample_id": "sample-01", "explanation": {}, "chat": {}}
    for index, (_, row) in enumerate(rows.iterrows(), 1):
        sample_id = f"sample-{index:02d}"
        fault_probs = {fault: float(row[f"prob__{fault}"]) for fault in schema.fault_classes
                       if f"prob__{fault}" in row.index and pd.notna(row[f"prob__{fault}"])}
        fact = build_fact_json(row=row, X_row=row, risk_7d=float(row["risk_7d"]),
                               display_fault=str(row["display_fault_type"]),
                               fault_probs=fault_probs, schema=schema)
        calls = []
        for mode, language in (("explanation", None), ("chat", "ru"), ("chat", "kk")):
            started = time.perf_counter()
            response = (engine.explain_asset(fact, prefer_llm=True) if mode == "explanation"
                        else engine.answer_engineer_question(QUESTIONS[language], fact, language))
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            guard = response["guardrail_status"]
            languages = ("ru", "kk") if language is None else (language,)
            returned = {code: verify_numeric_grounding(_language_text(response, code, mode == "chat"), fact)[0]
                        for code in languages}
            if index == 1:
                for code in languages:
                    text = response["answer"] if mode == "chat" else response[f"summary_{code}"]
                    anonymized = _anonymize_example(text, fact)
                    example[mode][code] = {"text": anonymized, "source": response["source"],
                                           "numeric_passed": verify_numeric_grounding(anonymized, fact)[0],
                                           "fallback_used": guard["fallback_used"]}
            # Retain pass/fail metrics only; rejected values/prose can reveal inputs.
            checks = [{"numeric_passed": check["numeric_passed"],
                       "language_passes": check.get("language_passes", {}),
                       "accepted": check["accepted"], "latency_ms": check["latency_ms"],
                       "generation_error": bool(check.get("error"))}
                      for check in guard["raw_checks"]]
            call = {"mode": mode, "languages": list(languages), "latency_ms": latency_ms,
                    "source": response["source"], "returned_passed": returned,
                    "raw_checks": checks, "attempts": guard["attempts"],
                    "retried": guard["attempts"] > 1, "fallback_used": guard["fallback_used"],
                    "outcome": guard["outcome"], "reason": guard["reason"]}
            calls.append(call)
            all_calls.append(call)
            if progress:
                print(f"[live_gguf] {sample_id} {mode}/{language or 'ru+kk'} "
                      f"{latency_ms:.0f}ms {guard['outcome']}", flush=True)
        samples.append({"sample_id": sample_id, "calls": calls})

    raw_checks = [check for call in all_calls for check in call["raw_checks"]]
    numeric_checks = [check for check in raw_checks if check["numeric_passed"] is not None]
    first_checks = [call["raw_checks"][0] for call in all_calls
                    if call["raw_checks"] and call["raw_checks"][0]["numeric_passed"] is not None]
    returned_checks = [passed for call in all_calls for passed in call["returned_passed"].values()]
    latencies = [call["latency_ms"] for call in all_calls]
    native_backend = before["backend_name"].startswith("soup_gguf:")
    native_exercised = native_backend and bool(numeric_checks)
    completed = native_backend and bool(samples) and all(
        any(check["numeric_passed"] is not None for call in sample["calls"] for check in call["raw_checks"])
        for sample in samples)
    summary = {
        "distinct_assets": len(samples), "response_calls": len(all_calls),
        "returned_checks": len(returned_checks), "returned_passed": sum(returned_checks),
        "returned_pass_rate": _rate(sum(returned_checks), len(returned_checks)),
        "raw_attempts": len(raw_checks), "raw_numeric_checks": len(numeric_checks),
        "raw_passed": sum(check["numeric_passed"] is True for check in numeric_checks),
        "raw_pass_rate": _rate(sum(check["numeric_passed"] is True for check in numeric_checks), len(numeric_checks)),
        "first_raw_checked_calls": len(first_checks),
        "first_raw_pass_rate": _rate(sum(check["numeric_passed"] is True for check in first_checks), len(first_checks)),
        "generation_errors": sum(bool(check["generation_error"]) for check in raw_checks),
        "retry_calls": sum(call["retried"] for call in all_calls),
        "retry_rate": _rate(sum(call["retried"] for call in all_calls), len(all_calls)),
        "fallback_calls": sum(call["fallback_used"] for call in all_calls),
        "fallback_rate": _rate(sum(call["fallback_used"] for call in all_calls), len(all_calls)),
        "latency_ms": {"median": round(statistics.median(latencies), 2) if latencies else None,
                       "mean": round(statistics.mean(latencies), 2) if latencies else None,
                       "max": max(latencies) if latencies else None},
    }
    return {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "evaluation_completed": completed, "native_exercised": native_exercised,
            "selection": {"artifact": "ui_bundle.parquet", "method": "highest risk row per distinct asset",
                          "languages": ["ru", "kk"]},
            "scope": "Numeric grounding only; rounding tolerance and approved domain constants apply. "
                     "These observations do not measure semantic correctness or guarantee future responses.",
            "privacy": "Anonymous sample IDs, metrics and one anonymized returned-answer example; "
                       "no source rows, fact JSON, prompts or raw generated candidates.",
            "status_before": before, "status_after": _public_status(engine),
            "summary": summary, "samples": samples, "example": example}


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    status = report["status_before"]
    def percent(value: float | None) -> str:
        return f"{value * 100:.1f}%" if value is not None else "not measured"
    lines = ["# Local GGUF numeric grounding report", "",
             f"Generated: {report['generated_at_utc']}", "",
             f"Active backend: `{status['backend_name']}`. Model: `{status['model_file']}`. "
             f"Acceleration: `{status['acceleration']}`; requested GPU layers: {status['n_gpu_layers']}.", "",
             f"Native inference exercised: **{report['native_exercised']}**. "
             f"Evaluation completed: **{report['evaluation_completed']}**.", "",
             f"Load error: {status['load_error'] or 'none'}.", "",
             f"Selected {summary['distinct_assets']} distinct highest-risk assets from `ui_bundle.parquet`. "
             f"One bilingual explanation plus RU and KK chat per asset: {summary['response_calls']} calls, "
             f"{summary['returned_checks']} language checks.", "",
             "| Metric | Observed |", "| --- | ---: |",
             f"| Raw candidate numeric pass | {percent(summary['raw_pass_rate'])} "
             f"({summary['raw_passed']}/{summary['raw_numeric_checks']}) |",
             f"| First raw candidate numeric pass | {percent(summary['first_raw_pass_rate'])} |",
             f"| Returned language numeric pass | {percent(summary['returned_pass_rate'])} "
             f"({summary['returned_passed']}/{summary['returned_checks']}) |",
             f"| Retried calls | {summary['retry_calls']} ({percent(summary['retry_rate'])}) |",
             f"| Deterministic fallback calls | {summary['fallback_calls']} ({percent(summary['fallback_rate'])}) |",
             f"| Generation errors | {summary['generation_errors']} |",
             f"| Median / maximum call latency, ms | {summary['latency_ms']['median']} / {summary['latency_ms']['max']} |", "",
             "Raw rates count candidates actually received, including retries. Failed or empty generation "
             "has no numeric pass result; generation errors are reported separately. Returned rates include "
             "deterministic fallbacks. A fallback is not a successful raw model answer.", "",
             report["scope"], "", report["privacy"], "",
             "| Sample | Call | Latency, ms | Raw pass by attempt | Returned checks | Retry | Fallback |",
             "| --- | --- | ---: | --- | --- | --- | --- |"]
    for sample in report["samples"]:
        for call in sample["calls"]:
            raw = ", ".join("pass" if check["numeric_passed"] is True else "fail"
                            if check["numeric_passed"] is False else "unavailable"
                            for check in call["raw_checks"]) or "unavailable"
            returned = ", ".join(f"{lang}: {'pass' if passed else 'fail'}"
                                 for lang, passed in call["returned_passed"].items())
            lines.append(f"| {sample['sample_id']} | {call['mode']}/{' + '.join(call['languages'])} | "
                         f"{call['latency_ms']} | {raw} | {returned} | {call['retried']} | {call['fallback_used']} |")
    selection = report['selection']
    if selection.get('ui_bundle_sha256'):
        lines.extend(['', f"UI artifact SHA-256: `{selection['ui_bundle_sha256']}`.",
                      f"Saved CV protocol: `{selection['oof_protocol'] or 'unavailable'}`."])
    if "load_latency_ms" in report:
        lines.extend(["", f"Model load latency: {report['load_latency_ms']} ms."])
    lines.extend(["", "## Anonymized returned-answer example", "",
                  "These are returned answers after the guardrail. The source and fallback flag identify "
                  "whether each example came from native inference or the deterministic template."])
    for mode, values in report.get("example", {}).items():
        if mode not in {"explanation", "chat"}:
            continue
        for language, result in values.items():
            lines.extend(["", f"**{mode} / {language}** · source `{result['source']}` · "
                          f"fallback `{result['fallback_used']}` · numeric pass `{result['numeric_passed']}`", "",
                          result["text"]])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", "--assets", type=int, default=10)
    parser.add_argument("--artifacts", type=Path, default=REPO_ROOT / "artifacts")
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "docs")
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()
    # Initialize the parquet runtime before pandas on Windows. This also keeps
    # native extensions out of the argparse-only --help path.
    import pyarrow.parquet as parquet
    from llm.inference_local import LocalExplainerEngine
    from src.schema import ResolvedSchema

    ui_path = args.artifacts / "ui_bundle.parquet"
    with ui_path.open('rb') as file:
        ui_sha256 = hashlib.file_digest(file, 'sha256').hexdigest()
    summary_path = args.artifacts / 'cv_summary.json'
    protocol = (json.loads(summary_path.read_text(encoding='utf-8')).get('oof_protocol')
                if summary_path.is_file() else None)
    rows = parquet.read_table(ui_path).to_pandas()
    schema = ResolvedSchema.from_dict(json.loads((args.artifacts / "ui_schema.json").read_text(encoding="utf-8")))
    selected = select_high_risk_assets(rows, args.sample_size)
    started = time.perf_counter()
    engine = LocalExplainerEngine(gguf_path=args.gguf, max_tokens=args.max_tokens, temperature=0.0)
    load_latency_ms = round((time.perf_counter() - started) * 1000, 2)
    report = evaluate_assets(engine, selected, schema, progress=True)
    report['selection'].update(ui_bundle_sha256=ui_sha256, oof_protocol=protocol)
    report["load_latency_ms"] = load_latency_ms
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "llm_grounding_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "llm_grounding_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"backend": engine.backend_name, "native_exercised": report["native_exercised"],
                      "evaluation_completed": report["evaluation_completed"],
                      "load_latency_ms": load_latency_ms, "summary": report["summary"]}, ensure_ascii=False), flush=True)
    return 0 if report["evaluation_completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
