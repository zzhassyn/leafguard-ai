"""100% Local LLM Runtime for Soup-finetuned RU/KZ Engineering Explainer & Shift Copilot.

Supports (in priority order):
1. Local GGUF exported by Soup (`soup export --format gguf --quant q4_k_m`) via llama-cpp-python
2. Local Ollama server (`http://127.0.0.1:11434`) running the exported Soup GGUF
3. Instant deterministic RU/KZ grounded engine (zero external APIs, works on any CPU machine!)

Every LLM response passes through `verify_numeric_grounding()` before reaching the engineer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from llm.guardrail import verify_numeric_grounding
from src.explain import FAULT_META, render_deterministic_bilingual_explanation


class LocalExplainerEngine:
    def __init__(
        self,
        gguf_path: str | Path | None = None,
        ollama_model: str = "",
        max_tokens: int = 380,
        temperature: float = 0.1,
    ) -> None:
        self.gguf_path = Path(gguf_path) if gguf_path else None
        self.ollama_model = ollama_model.strip()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._llama = None
        self.backend_name = "deterministic_grounded"

        if self.gguf_path and self.gguf_path.exists():
            try:
                from llama_cpp import Llama

                self._llama = Llama(
                    model_path=str(self.gguf_path),
                    n_ctx=2048,
                    n_gpu_layers=-1,
                    verbose=False,
                )
                self.backend_name = f"soup_gguf:{self.gguf_path.name}"
            except Exception:
                self._llama = None

        if self._llama is None and self.ollama_model:
            self.backend_name = f"local_ollama:{self.ollama_model}"

    def _generate_raw(self, system_prompt: str, user_prompt: str) -> str | None:
        if self._llama is not None:
            resp = self._llama.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            return resp["choices"][0]["message"]["content"]

        if self.ollama_model:
            try:
                r = httpx.post(
                    "http://127.0.0.1:11434/api/chat",
                    json={
                        "model": self.ollama_model,
                        "stream": False,
                        "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                    timeout=18.0,
                )
                if r.status_code == 200:
                    return r.json().get("message", {}).get("content")
            except Exception:
                return None
        return None

    def explain_asset(self, fact: dict[str, Any], prefer_llm: bool = True) -> dict[str, Any]:
        """Return grounded RU/KZ explanation with strict Numeric Guardrail verification."""
        base = render_deterministic_bilingual_explanation(fact)
        if not prefer_llm or (self._llama is None and not self.ollama_model):
            return base

        sys_p = (
            "Ты — ИИ-инженер ТОиР LeafGuard. Верни СТРОГО валидный JSON с ключами "
            "summary_ru, summary_kk, short_ru, short_kk. Используй ТОЛЬКО числа из входного JSON."
        )
        compact_fact = json.dumps(
            {
                "asset_id": fact["asset_id"],
                "asset_type": fact["asset_type"],
                "risk_7d_pct": fact["risk_7d_pct"],
                "fault_type": fact["fault_type"],
                "load_pct": fact["load_pct"],
                "ambient_temp": fact["ambient_temp"],
                "days_since_repair": fact["days_since_repair"],
                "top_deviations": fact["top_deviations"][:3],
            },
            ensure_ascii=False,
        )
        raw = self._generate_raw(sys_p, compact_fact)
        if not raw:
            return base

        try:
            start = raw.find("{")
            end = raw.rfind("}")
            parsed = json.loads(raw[start : end + 1]) if start != -1 and end > start else {}
            merged_text = " ".join(str(parsed.get(k, "")) for k in ("summary_ru", "summary_kk", "short_ru", "short_kk"))
            ok, bad_nums = verify_numeric_grounding(merged_text, fact)
            if ok and parsed.get("summary_ru") and parsed.get("summary_kk"):
                base["summary_ru"] = str(parsed["summary_ru"])
                base["summary_kk"] = str(parsed["summary_kk"])
                if parsed.get("short_ru"):
                    base["short_ru"] = str(parsed["short_ru"])
                if parsed.get("short_kk"):
                    base["short_kk"] = str(parsed["short_kk"])
                base["source"] = self.backend_name
                base["grounding_verified"] = True
                return base
            base["guardrail_rejected_nums"] = bad_nums
        except Exception:
            pass
        return base

    def answer_engineer_question(self, question: str, fact: dict[str, Any], lang: str = "ru") -> dict[str, Any]:
        """Answer an interactive engineer question grounded strictly in the asset's Fact-JSON."""
        q_lower = question.lower()
        is_kk = lang == "kk" or any(ch in q_lower for ch in "әғқңөұүһі") or "неге" in q_lower or "қандай" in q_lower

        if self._llama is not None or self.ollama_model:
            sys_p = (
                "Ты — локальный ИИ-помощник инженера ТОиР (LeafGuard). "
                "Отвечай на языке вопроса (русский или казахский), кратко (3–5 предложений), "
                "опираясь ТОЛЬКО на числа из JSON контекста."
            )
            ctx = json.dumps(fact, ensure_ascii=False)
            raw = self._generate_raw(sys_p, f"JSON контекст:\n{ctx}\n\nВопрос инженера: {question}")
            if raw:
                ok, _ = verify_numeric_grounding(raw, fact)
                if ok:
                    return {"answer": raw.strip(), "source": self.backend_name, "grounding_verified": True}

        # Deterministic strictly-grounded copilot response (instant & zero-hallucination!)
        expl = render_deterministic_bilingual_explanation(fact)
        fmeta = FAULT_META.get(fact["fault_type"], FAULT_META["healthy"])
        devs = fact.get("top_deviations", [])

        if is_kk:
            lines = [
                f"**{fact['asset_id']} ({fact['asset_type_kk']}, цех {fact['workshop']}) — {fact['date']}**",
                expl["summary_kk"],
            ]
            if any(w in q_lower for w in ("не істеу", "тексер", "бөлшек", "жөнде", "жоспар", "шара")):
                lines.append(f"\n**Жеделдігі:** {fmeta['urgency_kk']}")
                lines.append("**Бригадаға арналған тексеру тізімі:**")
                for i, step in enumerate(fmeta["checklist_kk"], 1):
                    lines.append(f"{i}. {step}")
            elif devs:
                lines.append("\n**Датчиктердің нормадан ауытқуы (ағымдағы жүктеме үшін):**")
                for b in expl["bullets_kk"]:
                    lines.append(f"• {b}")
                lines.append(f"\n**Ұсыныс:** {fmeta['checklist_kk'][0]}")
            return {"answer": "\n".join(lines), "source": "deterministic_grounded", "grounding_verified": True}

        lines = [
            f"**{fact['asset_id']} ({fact['asset_type_ru']}, цех {fact['workshop']}) — {fact['date']}**",
            expl["summary_ru"],
        ]
        if any(w in q_lower for w in ("что делать", "провер", "ремонт", "запчаст", "чек", "план", "шаг")):
            lines.append(f"\n**Срочность:** {fmeta['urgency_ru']}")
            lines.append("**Чек-лист для бригады ТОиР:**")
            for i, step in enumerate(fmeta["checklist_ru"], 1):
                lines.append(f"{i}. {step}")
        elif devs:
            lines.append("\n**Отклонения датчиков от нормы при текущей нагрузке:**")
            for b in expl["bullets_ru"]:
                lines.append(f"• {b}")
            lines.append(f"\n**Первоочередное действие:** {fmeta['checklist_ru'][0]}")
        return {"answer": "\n".join(lines), "source": "deterministic_grounded", "grounding_verified": True}
