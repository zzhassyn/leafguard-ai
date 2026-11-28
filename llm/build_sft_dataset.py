"""Build a strictly grounded RU/KZ engineering SFT dataset (JSONL) for Soup fine-tuning.

Reads trained ML artifacts & data, generates Fact-JSONs across all 7 fault classes + healthy,
synthesizes crisp bilingual engineering reports & Q&A pairs, and verifies 100% numeric grounding
before writing llm/data/train.jsonl for `soup train --config llm/soup.yaml`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def build_sft_dataset(
    data_dir: str | Path = "data",
    artifacts_dir: str | Path = "artifacts",
    out_path: str | Path = "llm/data/train.jsonl",
    max_examples: int = 1600,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    data_dir = Path(data_dir)
    art_dir = Path(artifacts_dir)
    bundle = joblib.load(art_dir / "model_bundle.joblib")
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
    # Stratified sample: all 7 fault classes heavily represented + healthy examples
    selected_idx: list[int] = []
    per_class = max(40, max_examples // (len(schema.fault_classes) + 2))
    for cls_name in schema.fault_classes + [schema.healthy_label]:
        idx = np.flatnonzero(train_df[target_col].astype(str).to_numpy() == cls_name)
        if len(idx) == 0:
            continue
        take = min(len(idx), per_class if cls_name != schema.healthy_label else per_class)
        chosen = rng.choice(idx, size=take, replace=False)
        selected_idx.extend(chosen.tolist())

    rng.shuffle(selected_idx)
    out_file = Path(out_path)
    ensure_dir(out_file.parent)

    written = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for pos in selected_idx[:max_examples]:
            row = train_df.iloc[pos]
            X_row = X_train.iloc[pos]
            true_fault = str(row[target_col])
            r_val = float(risks[pos])
            fp_map = {c: float(fprobs[pos, j]) for j, c in enumerate(schema.fault_classes)}

            fact = build_fact_json(row, X_row, r_val, true_fault, fp_map, schema)
            expl = render_deterministic_bilingual_explanation(fact)

            # Task 1: Structured Bilingual Report Generation (RU + KZ)
            fact_compact = json.dumps(
                {
                    "asset_id": fact["asset_id"],
                    "asset_type": fact["asset_type"],
                    "workshop": fact["workshop"],
                    "date": fact["date"],
                    "risk_7d_pct": fact["risk_7d_pct"],
                    "fault_type": fact["fault_type"],
                    "load_pct": fact["load_pct"],
                    "ambient_temp": fact["ambient_temp"],
                    "days_since_repair": fact["days_since_repair"],
                    "top_deviations": fact["top_deviations"][:3],
                },
                ensure_ascii=False,
            )
            assistant_json = json.dumps(
                {
                    "summary_ru": expl["summary_ru"],
                    "summary_kk": expl["summary_kk"],
                    "short_ru": expl["short_ru"],
                    "short_kk": expl["short_kk"],
                    "urgency_ru": expl["urgency_ru"],
                    "urgency_kk": expl["urgency_kk"],
                    "checklist_ru": expl["checklist_ru"],
                    "checklist_kk": expl["checklist_kk"],
                },
                ensure_ascii=False,
            )
            ok, _ = verify_numeric_grounding(assistant_json, fact)
            if not ok:
                continue

            record_report = {
                "instruction": (
                    f"{SYSTEM_PROMPT}\nСформируй двуязычное инженерное заключение (RU и KZ) "
                    "в формате JSON по данным модели и датчиков."
                ),
                "input": fact_compact,
                "output": assistant_json,
            }
            f.write(json.dumps(record_report, ensure_ascii=False) + "\n")
            written += 1

            # Task 2 (every 3rd example): Conversational Shift Copilot Q&A (RU or KZ)
            if written % 3 == 0 and true_fault != schema.healthy_label:
                fmeta = FAULT_META.get(true_fault, FAULT_META["healthy"])
                if written % 2 == 0:
                    q = f"Почему агрегат {fact['asset_id']} в зоне риска и что проверить бригаде в первую очередь?"
                    a = (
                        f"{expl['summary_ru']} Срочность: {fmeta['urgency_ru']}. "
                        f"План проверки: 1) {fmeta['checklist_ru'][0]} 2) {fmeta['checklist_ru'][1]}"
                    )
                else:
                    q = f"{fact['asset_id']} агрегатында қандай ақау қаупі бар және бригада нені тексеруі керек?"
                    a = (
                        f"{expl['summary_kk']} Жеделдігі: {fmeta['urgency_kk']}. "
                        f"Тексеру жоспары: 1) {fmeta['checklist_kk'][0]} 2) {fmeta['checklist_kk'][1]}"
                    )
                ok_qa, _ = verify_numeric_grounding(a, fact)
                if ok_qa:
                    rec_qa = {
                        "instruction": f"{SYSTEM_PROMPT}\nОтветь на вопрос инженера строго по фактам JSON.",
                        "input": f"Контекст: {fact_compact}\nВопрос: {q}",
                        "output": a,
                    }
                    f.write(json.dumps(rec_qa, ensure_ascii=False) + "\n")
                    written += 1

    print(f"[build_sft_dataset] Wrote {written} 100%-grounded RU/KZ SFT examples -> {out_file}")
    return out_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--out", default="llm/data/train.jsonl")
    parser.add_argument("--max-examples", type=int, default=1600)
    args = parser.parse_args()
    build_sft_dataset(args.data_dir, args.artifacts_dir, args.out, args.max_examples)
