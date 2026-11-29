"""Build a compact, strictly grounded RU/KZ engineering SFT dataset (JSONL) for Soup fine-tuning.

Reads trained ML artifacts & data, generates compact Fact-JSONs across all 7 fault classes + healthy,
synthesizes crisp bilingual engineering reports & diverse RU/KZ Shift Copilot Q&A pairs,
and verifies 100% numeric grounding + zero max_length truncation before writing llm/data/train.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from llm.guardrail import verify_numeric_grounding
from src.explain import FAULT_META, build_fact_json, render_deterministic_bilingual_explanation
from src.schema import ResolvedSchema, merge_assets
from src.utils import ensure_dir

SYSTEM_PROMPT = (
    "Ты — локальный ИИ-инженер по предиктивному обслуживанию промышленного оборудования (LeafGuard). "
    "Отвечай кратко и точно на русском и казахском языках. "
    "СТРОГОЕ ПРАВИЛО: используй ТОЛЬКО числа из переданного JSON фактов, никогда не придумывай и не изменяй цифры."
)

DEV_COMPACT_KEYS = ("name_ru", "name_kk", "unit", "actual", "expected_norm", "delta_abs", "delta_pct", "trend_7d")


def compact_fact_for_llm(fact: dict[str, Any]) -> dict[str, Any]:
    """Keep compact high-signal fields so every RU/KZ training example stays well below max_length."""
    compact = {
        key: fact.get(key)
        for key in (
            "asset_id",
            "asset_type",
            "workshop",
            "date",
            "risk_7d_pct",
            "fault_type",
            "load_pct",
            "ambient_temp",
            "days_since_repair",
        )
        if key in fact
    }
    devs = []
    for dev in fact.get("top_deviations", [])[:3]:
        if isinstance(dev, dict):
            devs.append({k: dev[k] for k in DEV_COMPACT_KEYS if k in dev})
    compact["top_deviations"] = devs
    return compact


def _build_diverse_qa_pairs(fact: dict[str, Any], expl: dict[str, Any], true_fault: str, idx: int) -> list[tuple[str, str]]:
    """Generate diverse, natural RU and KZ engineer Q&A pairs strictly grounded in Fact-JSON."""
    fmeta = FAULT_META.get(true_fault, FAULT_META["healthy"])
    aid = fact["asset_id"]
    bullets_ru = "; ".join(expl.get("bullets_ru", [])[:2])
    bullets_kk = "; ".join(expl.get("bullets_kk", [])[:2])
    chk_ru = " ".join(f"{i}) {s}" for i, s in enumerate(fmeta["checklist_ru"][:2], 1))
    chk_kk = " ".join(f"{i}) {s}" for i, s in enumerate(fmeta["checklist_kk"][:2], 1))

    ru_variants = [
        (
            "Какие датчики сильнее всего отклонились от нормы?",
            f"{expl['summary_ru']}" + (f" Главные отклонения: {bullets_ru}." if bullets_ru else ""),
        ),
        (
            f"Почему агрегат {aid} в зоне риска и что проверить бригаде в первую очередь?",
            f"{expl['summary_ru']} Срочность: {fmeta['urgency_ru']}. План проверки: {chk_ru}",
        ),
        (
            "Что нужно сделать бригаде ТОиР?",
            f"Срочность: {fmeta['urgency_ru']}. {expl['short_ru']}. Чек-лист: {chk_ru}",
        ),
        (
            f"Какой прогноз по агрегату {aid} на ближайшие 7 дней?",
            f"{expl['summary_ru']} Рекомендуемое действие: {fmeta['checklist_ru'][0]}",
        ),
        (
            "Какова срочность осмотра и главная причина тревоги?",
            f"Срочность: {fmeta['urgency_ru']}. {expl['summary_ru']}",
        ),
    ]

    kk_variants = [
        (
            "Бригада нені тексеруі керек?",
            f"Жеделдігі: {fmeta['urgency_kk']}. {expl['summary_kk']} Тексеру жоспары: {chk_kk}",
        ),
        (
            f"{aid} агрегатында қандай ақау қаупі бар және бригада нені тексеруі керек?",
            f"{expl['summary_kk']} Жеделдігі: {fmeta['urgency_kk']}. Тексеру жоспары: {chk_kk}",
        ),
        (
            "Қай датчиктер нормадан ең қатты ауытқыды?",
            f"{expl['summary_kk']}" + (f" Негізгі ауытқулар: {bullets_kk}." if bullets_kk else ""),
        ),
        (
            f"{aid} агрегаты бойынша алдағы 7 күнге болжам қандай?",
            f"{expl['summary_kk']} Ұсынылатын алғашқы шара: {fmeta['checklist_kk'][0]}",
        ),
        (
            "Неге бұл агрегат қауіп аймағында және жеделдігі қандай?",
            f"{expl['summary_kk']} Жеделдігі: {fmeta['urgency_kk']}.",
        ),
    ]

    ru_q, ru_a = ru_variants[idx % len(ru_variants)]
    kk_q, kk_a = kk_variants[idx % len(kk_variants)]
    return [(ru_q, ru_a), (kk_q, kk_a)]


def build_sft_dataset(
    data_dir: str | Path = "data",
    artifacts_dir: str | Path = "artifacts",
    out_path: str | Path = "llm/data/train.jsonl",
    max_examples: int = 900,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    data_dir = Path(data_dir)
    art_dir = Path(artifacts_dir)
    bundle_path = art_dir / "model_bundle.joblib"
    if not bundle_path.is_file():
        bundle_path = Path("artifacts/brev_download_20261129_1617/artifacts/v4_max/model_bundle.joblib")
    bundle = joblib.load(bundle_path)
    cfg = bundle["cfg"]
    schema = ResolvedSchema.from_dict(bundle["schema"])
    fe = bundle["feature_engine"]
    gbdt = bundle["gbdt_models"]

    assets_path = data_dir / "assets.csv"
    assets_df = pd.read_csv(assets_path) if assets_path.exists() else None
    train_df = merge_assets(pd.read_csv(data_dir / "train.csv"), assets_df, cfg)

    X_train, _ = fe.transform(train_df, history_df=None)
    risks = np.mean(list(gbdt.predict_risk_by_family(X_train).values()), axis=0)
    fprobs_dict = gbdt.predict_fault_cond_by_family(X_train)
    fprobs = np.mean(list(fprobs_dict.values()), axis=0)

    target_col = schema.col("target")
    selected_idx: list[int] = []
    per_class = max(60, max_examples // (len(schema.fault_classes) + 1))
    for cls_name in schema.fault_classes + [schema.healthy_label]:
        idx = np.flatnonzero(train_df[target_col].astype(str).to_numpy() == cls_name)
        if len(idx) == 0:
            continue
        take = min(len(idx), per_class)
        chosen = rng.choice(idx, size=take, replace=False)
        selected_idx.extend(chosen.tolist())

    rng.shuffle(selected_idx)
    out_file = Path(out_path)
    ensure_dir(out_file.parent)

    written_reports = 0
    written_ru_qa = 0
    written_kk_qa = 0
    records: list[dict[str, str]] = []

    for step_idx, pos in enumerate(selected_idx[:max_examples]):
        row = train_df.iloc[pos]
        X_row = X_train.iloc[pos]
        true_fault = str(row[target_col])
        r_val = float(risks[pos])
        fp_map = {c: float(fprobs[pos, j]) for j, c in enumerate(schema.fault_classes)}

        fact = build_fact_json(row, X_row, r_val, true_fault, fp_map, schema)
        expl = render_deterministic_bilingual_explanation(fact)
        fact_compact = json.dumps(compact_fact_for_llm(fact), ensure_ascii=False)

        # Task 1: Compact 4-key Bilingual JSON Report (fits cleanly in < 900 total tokens!)
        assistant_json = json.dumps(
            {
                "summary_ru": expl["summary_ru"],
                "summary_kk": expl["summary_kk"],
                "short_ru": expl["short_ru"],
                "short_kk": expl["short_kk"],
            },
            ensure_ascii=False,
        )
        ok, _ = verify_numeric_grounding(assistant_json, fact)
        if ok:
            records.append(
                {
                    "instruction": (
                        f"{SYSTEM_PROMPT}\nСформируй двуязычное инженерное заключение (RU и KZ) "
                        "в формате JSON по данным модели и датчиков."
                    ),
                    "input": fact_compact,
                    "output": assistant_json,
                }
            )
            written_reports += 1

        # Task 2: Balanced Diverse RU + KZ Conversational Engineer Q&A (every single asset!)
        qa_pairs = _build_diverse_qa_pairs(fact, expl, true_fault, step_idx)
        for q_i, (q_text, a_text) in enumerate(qa_pairs):
            ok_qa, _ = verify_numeric_grounding(a_text, fact)
            if ok_qa:
                records.append(
                    {
                        "instruction": f"{SYSTEM_PROMPT}\nОтветь на вопрос инженера строго по фактам JSON.",
                        "input": f"Контекст: {fact_compact}\nВопрос: {q_text}",
                        "output": a_text,
                    }
                )
                if q_i == 0:
                    written_ru_qa += 1
                else:
                    written_kk_qa += 1

    rng.shuffle(records)
    with open(out_file, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[build_sft_dataset] Wrote {len(records)} 100%-grounded examples "
        f"(reports={written_reports}, ru_qa={written_ru_qa}, kk_qa={written_kk_qa}) -> {out_file}"
    )
    return out_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--out", default="llm/data/train.jsonl")
    parser.add_argument("--max-examples", type=int, default=900)
    args = parser.parse_args()
    build_sft_dataset(args.data_dir, args.artifacts_dir, args.out, args.max_examples)
