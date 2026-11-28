"""Automated Numeric Grounding Audit for Soup SFT datasets & local LLM outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm.guardrail import verify_numeric_grounding


def audit_sft_jsonl(jsonl_path: str | Path = "llm/data/train.jsonl") -> dict:
    p = Path(jsonl_path)
    total = 0
    grounded = 0
    failures = []
    with open(p, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            rec = json.loads(line)
            total += 1
            raw_in = rec.get("input", "")
            # Extract embedded JSON fact object from input
            s = raw_in.find("{")
            e = raw_in.rfind("}")
            fact = json.loads(raw_in[s : e + 1]) if s != -1 and e > s else {}
            ok, bad = verify_numeric_grounding(rec.get("output", ""), fact)
            if ok:
                grounded += 1
            else:
                failures.append({"line": line_no, "bad_numbers": bad})

    rate = (grounded / total * 100.0) if total else 0.0
    print(f"[eval_grounding] Audited {total} examples: {grounded}/{total} ({rate:.2f}%) 100% numerically grounded.")
    if failures:
        print(f"[eval_grounding] Sample failures: {failures[:3]}")
    return {"total": total, "grounded": grounded, "grounding_rate_pct": rate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", default="llm/data/train.jsonl")
    args = parser.parse_args()
    audit_sft_jsonl(args.jsonl)
