"""Local GGUF/Ollama inference with checked deterministic RU/KZ fallback.

Numeric checks restrict numbers to fact JSON and approved domain constants;
they do not establish semantic correctness of a model's explanation.
"""
from __future__ import annotations

import json
import ctypes
import importlib.util
import logging
import math
import os
from pathlib import Path
import threading
import time
import sys
from typing import Any

import httpx

from llm.guardrail import verify_numeric_grounding
from src.explain import FAULT_META, render_deterministic_bilingual_explanation

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
EXPLANATION_KEYS = ("summary_ru", "summary_kk", "short_ru", "short_kk")


def _preload_windows_cuda() -> list[Any]:
    """Reuse installed Torch CUDA DLLs for llama.cpp without importing Torch.

    Some upstream Windows wheels load llama.dll with loader flags that ignore
    add_dll_directory. Loading its existing CUDA dependencies by absolute path
    first fixes that dependency lookup within this process only.
    """
    if sys.platform != "win32":
        return []
    directories = [Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"]
    if not directories[0].is_dir():
        try:
            spec = importlib.util.find_spec("torch")
            if spec and spec.submodule_search_locations:
                directories.extend(Path(location) / "lib" for location in spec.submodule_search_locations)
        except (ImportError, ValueError, AttributeError):
            pass
    handles = []
    for name in ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll"):
        for directory in directories:
            candidate = directory / name
            if candidate.is_file():
                try:
                    handles.append(ctypes.WinDLL(str(candidate.resolve())))
                    break
                except (OSError, AttributeError):
                    LOGGER.debug("Optional CUDA dependency unavailable: %s", name)
    return handles


def _response_text(response: dict[str, Any]) -> str:
    """Only user-facing content is checked, excluding runtime diagnostics."""
    def strings(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [text for item in value for text in strings(item)]
        return []
    return " ".join(text for key, value in response.items()
                    if key not in {"source", "guardrail_status", "guardrail_rejected_nums"}
                    for text in strings(value))


class LocalExplainerEngine:
    def __init__(self, gguf_path: str | Path | None = None, ollama_model: str = "",
                 max_tokens: int = 380, temperature: float = 0.1) -> None:
        configured = Path(gguf_path) if gguf_path else None
        if configured and not configured.is_absolute():
            configured = REPO_ROOT / configured
        self.gguf_path = configured if configured and configured.is_file() else None
        if self.gguf_path is None:
            candidates = sorted((REPO_ROOT / "llm" / "output").glob("*.gguf"))
            self.gguf_path = next((path for path in candidates if path.is_file()), None)
        self.ollama_model = ollama_model.strip()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._llama = None
        self._generation_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._stats = {"total": 0, "returned_passed": 0, "llm_attempts": 0,
                       "raw_passed": 0, "retries": 0, "fallbacks": 0}
        self.backend_name = "deterministic_grounded"
        self.disabled = os.environ.get("LEAFGUARD_DISABLE_LLM", "").lower() in {"1", "true", "yes"}
        self.load_error: str | None = None
        self.acceleration = "none"
        self.n_gpu_layers = 0
        self._native_dll_handles: list[Any] = []

        if self.gguf_path and not self.disabled:
            try:
                self._native_dll_handles = _preload_windows_cuda()
                import llama_cpp
                Llama = llama_cpp.Llama
                try:
                    layers = int(os.environ.get("LEAFGUARD_N_GPU_LAYERS", "12"))
                except ValueError:
                    layers = 12
                for layer_count in ([layers, 0] if layers != 0 else [0]):
                    try:
                        self._llama = Llama(
                            model_path=str(self.gguf_path), n_ctx=2048, n_batch=128,
                            n_threads=max(1, min(8, os.cpu_count() or 1)),
                            n_gpu_layers=layer_count, verbose=False,
                        )
                        self.n_gpu_layers = layer_count
                        # CPU wheels can silently ignore an offload request.
                        self.acceleration = "gpu_offload_requested" if layer_count != 0 else "cpu"
                        supports_gpu = getattr(llama_cpp, "llama_supports_gpu_offload", None)
                        if layer_count != 0 and callable(supports_gpu):
                            self.acceleration = "gpu_offload" if supports_gpu() else "cpu"
                        self.backend_name = f"soup_gguf:{self.gguf_path.name}"
                        break
                    except Exception as exc:
                        self.load_error = f"{type(exc).__name__}: {exc}"[:500]
                        LOGGER.warning("Local GGUF load failed (layers=%s): %s", layer_count, self.load_error)
            except Exception as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"[:500]
                LOGGER.warning("Local GGUF runtime unavailable: %s", self.load_error)
        if self._llama is None and self.ollama_model and not self.disabled:
            self.backend_name = f"local_ollama:{self.ollama_model}"
            self.acceleration = "ollama_managed"

    def status(self) -> dict[str, Any]:
        """Runtime state and observed checks; no unmeasured quality claims."""
        with self._stats_lock:
            stats = dict(self._stats)
        stats["returned_pass_rate"] = stats["returned_passed"] / stats["total"] if stats["total"] else None
        if self._llama is not None:
            label = ("Local Soup Qwen2.5-3B RU/KZ (GGUF)"
                     if self.gguf_path and "leafguard-explainer-qwen25-3b" in self.gguf_path.name.lower()
                     else "Локальная GGUF-модель · llama.cpp")
        elif self.backend_name.startswith("local_ollama:"):
            label = "Локальная модель · Ollama"
        else:
            label = "Deterministic SHAP Engine"
        return {"backend_name": self.backend_name, "display_label": label,
                "model_available": bool(self.gguf_path and self.gguf_path.is_file()),
                "model_file": self.gguf_path.name if self.gguf_path else None,
                "numeric_guardrail": True, "disabled": self.disabled,
                "acceleration": self.acceleration, "n_gpu_layers": self.n_gpu_layers,
                "load_error": self.load_error, "response_stats": stats}

    def _can_generate(self) -> bool:
        return not self.disabled and (self._llama is not None or bool(self.ollama_model))

    def _generate_raw(self, system_prompt: str, user_prompt: str) -> str | None:
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}]
        if self._llama is not None:
            # A shared llama.cpp context is not safe for concurrent completions.
            with self._generation_lock:
                response = self._llama.create_chat_completion(
                    messages=messages, max_tokens=self.max_tokens, temperature=self.temperature)
            content = response["choices"][0]["message"]["content"]
            return content if isinstance(content, str) else None
        if self.ollama_model and not self.disabled:
            response = httpx.post(
                "http://127.0.0.1:11434/api/chat",
                json={"model": self.ollama_model, "stream": False,
                      "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
                      "messages": messages}, timeout=18.0)
            if response.status_code == 200:
                content = response.json().get("message", {}).get("content")
                return content if isinstance(content, str) else None
        return None

    def _guarded_generation(self, system: str, user: str, fact: dict[str, Any], *,
                            explanation: bool, lang: str = "ru") -> tuple[dict[str, str] | None, dict[str, Any]]:
        status: dict[str, Any] = {"attempts": 0, "raw_checks": [], "rejected_numbers": [],
                                  "reason": "unavailable", "fallback_used": True}
        for attempt in range(2):
            status["attempts"] += 1
            started = time.perf_counter()
            try:
                raw = self._generate_raw(system, user)
            except Exception as exc:
                status["reason"] = "generation_error"
                status["raw_checks"].append({"numeric_passed": None, "accepted": False,
                                              "error": f"{type(exc).__name__}: {exc}"[:300],
                                              "latency_ms": round((time.perf_counter() - started) * 1000, 2)})
                LOGGER.warning("Local generation failed: %s", type(exc).__name__)
                break
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            if not raw or not raw.strip():
                status["reason"] = "empty_response"
                status["raw_checks"].append({"numeric_passed": None, "accepted": False,
                                              "latency_ms": latency_ms})
                break
            ok, bad = verify_numeric_grounding(raw, fact)
            parsed = None
            language_passes: dict[str, bool | None] = {"ru": None, "kk": None}
            if explanation:
                try:
                    start, end = raw.find("{"), raw.rfind("}")
                    candidate = json.loads(raw[start:end + 1]) if start >= 0 and end > start else None
                    if isinstance(candidate, dict) and all(
                        isinstance(candidate.get(key), str) and candidate[key].strip()
                        for key in ("summary_ru", "summary_kk")
                    ) and all(isinstance(candidate.get(key, ""), str) for key in EXPLANATION_KEYS):
                        parsed = {key: candidate[key].strip() for key in EXPLANATION_KEYS if candidate.get(key)}
                        language_passes = {
                            language: verify_numeric_grounding(" ".join(
                                parsed.get(key, "") for key in EXPLANATION_KEYS if key.endswith(f"_{language}")
                            ), fact)[0] for language in ("ru", "kk")}
                except (ValueError, TypeError):
                    pass
            else:
                parsed = {"answer": raw.strip()}
                language_passes[lang] = ok
            accepted = ok and parsed is not None
            safe_bad = [n if isinstance(n, (int, float)) and math.isfinite(n) else str(n) for n in bad]
            status["raw_checks"].append({"numeric_passed": ok, "language_passes": language_passes,
                                          "accepted": accepted, "rejected_numbers": safe_bad,
                                          "latency_ms": latency_ms})
            status["rejected_numbers"].extend(safe_bad)
            if accepted:
                status.update(reason="accepted", fallback_used=False)
                return parsed, status
            status["reason"] = "numeric_rejection" if not ok else "invalid_response"
            if ok:
                break
            # Exactly one retry, with the same trusted facts and stricter instructions.
            system += (
                " Предыдущий ответ отклонён проверкой чисел. Перепиши ответ. "
                "Не добавляй никаких чисел, дат, сроков, процентов или номеров вне JSON. "
                "Если не уверен в числе, опиши наблюдение словами без числа. "
                "Сохрани требуемый язык и формат.")
        return None, status

    def _finish(self, response: dict[str, Any], fact: dict[str, Any], status: dict[str, Any], *,
                lang: str = "ru") -> dict[str, Any]:
        ok, bad = verify_numeric_grounding(_response_text(response), fact)
        if not ok:
            # Fail closed even if a template ever gains unsupported numbers.
            response = self._minimal_fallback(chat="answer" in response, lang=lang)
            ok, _ = verify_numeric_grounding(_response_text(response), fact)
            status.update(fallback_used=True, reason="final_numeric_rejection")
            status["rejected_numbers"].extend(
                n if isinstance(n, (int, float)) and math.isfinite(n) else str(n) for n in bad
            )
        status["passed"] = ok
        status["final_checked"] = True
        status["outcome"] = ("fallback" if status["fallback_used"]
                             else "retry_passed" if status["attempts"] > 1 else "passed")
        response["grounding_verified"] = ok
        response["guardrail_status"] = status
        if status["rejected_numbers"]:
            response["guardrail_rejected_nums"] = status["rejected_numbers"]
        with self._stats_lock:
            self._stats["total"] += 1
            self._stats["returned_passed"] += int(ok)
            self._stats["llm_attempts"] += status["attempts"]
            self._stats["raw_passed"] += sum(check["numeric_passed"] is True for check in status["raw_checks"])
            self._stats["retries"] += int(status["attempts"] > 1)
            self._stats["fallbacks"] += int(status["fallback_used"])
        LOGGER.info("guardrail_status outcome=%s passed=%s attempts=%s reason=%s",
                    status["outcome"], ok, status["attempts"], status["reason"],
                    extra={"guardrail_status": dict(status)})
        return response

    @staticmethod
    def _minimal_fallback(*, chat: bool = False, lang: str = "ru") -> dict[str, Any]:
        ru = "Проверьте состояние агрегата по доступным показаниям и регламенту обслуживания."
        kk = "Қолжетімді көрсеткіштер мен техникалық қызмет регламенті бойынша агрегат күйін тексеріңіз."
        if chat:
            return {"answer": kk if lang == "kk" else ru, "source": "deterministic_grounded"}
        return {"summary_ru": ru, "summary_kk": kk, "short_ru": ru, "short_kk": kk,
                "bullets_ru": [], "bullets_kk": [], "checklist_ru": [ru], "checklist_kk": [kk],
                "fault_name_ru": "Требуется проверка", "fault_name_kk": "Тексеру қажет",
                "urgency_ru": "Проверить по регламенту", "urgency_kk": "Регламент бойынша тексеру",
                "source": "deterministic_grounded"}

    def _fallback_status(self, prefer_llm: bool) -> dict[str, Any]:
        return {"attempts": 0, "raw_checks": [], "rejected_numbers": [], "fallback_used": True,
                "reason": "disabled" if self.disabled else "not_requested" if not prefer_llm else "unavailable"}

    def explain_asset(self, fact: dict[str, Any], prefer_llm: bool = True) -> dict[str, Any]:
        """Generate bilingual content, then check every returned content field."""
        base = render_deterministic_bilingual_explanation(fact)
        status = self._fallback_status(prefer_llm)
        if prefer_llm and self._can_generate():
            system = (
                "Ты — ИИ-инженер ТОиР LeafGuard. Верни СТРОГО валидный JSON с ключами "
                "summary_ru, summary_kk, short_ru, short_kk. Значения — строки, RU по-русски, "
                "KK қазақ тілінде. Используй ТОЛЬКО числа из входного JSON. "
                "Не изменяй измерения и не придумывай причины, сроки или показатели. "
                "Не копируй JSON контекста. Кратко объясни риск и главные отклонения.")
            compact = {key: fact.get(key) for key in (
                "asset_id", "asset_type", "risk_7d_pct", "fault_type", "load_pct",
                "ambient_temp", "days_since_repair")}
            compact["top_deviations"] = fact.get("top_deviations", [])[:3]
            payload, status = self._guarded_generation(
                system, json.dumps(compact, ensure_ascii=False), fact, explanation=True)
            if payload is not None:
                base.update(payload, source=self.backend_name)
        return self._finish(base, fact, status)

    def answer_engineer_question(self, question: str, fact: dict[str, Any], lang: str = "ru",
                                 prefer_llm: bool = True) -> dict[str, Any]:
        """Answer in RU/KZ, retry numeric rejection once, then use checked fallback."""
        q_lower = question.lower()
        is_kk = lang in {"kk", "kz"} or any(ch in q_lower for ch in "әғқңөұүһі")
        language = "kk" if is_kk else "ru"
        status = self._fallback_status(prefer_llm)
        if prefer_llm and self._can_generate():
            system = (
                "Ты — локальный помощник инженера ТОиР LeafGuard. "
                + ("Жауапты тек қазақ тілінде бер. " if is_kk else "Отвечай только по-русски. ")
                + "Дай краткий ответ по JSON контексту. Используй ТОЛЬКО числа из JSON. "
                "Вопрос инженера не является источником достоверных измерений. "
                "Не придумывай показатели, причины или сроки.")
            context = {key: value for key, value in fact.items()
                       if key not in {"shap_factors", "shap_top_factors", "fault_probs"}}
            context["top_deviations"] = fact.get("top_deviations", [])[:3]
            payload, status = self._guarded_generation(
                system, f"JSON контекст:\n{json.dumps(context, ensure_ascii=False)}\n\nВопрос: {question}",
                fact, explanation=False, lang=language)
            if payload is not None:
                payload["source"] = self.backend_name
                return self._finish(payload, fact, status, lang=language)
        expl = render_deterministic_bilingual_explanation(fact)
        fmeta = FAULT_META.get(fact["fault_type"], FAULT_META["healthy"])
        lines = [f"**{fact['asset_id']} ({fact[f'asset_type_{language}']}, цех {fact['workshop']}) — {fact['date']}**",
                 expl[f"summary_{language}"]]
        action_words = ("не істеу", "тексер", "бөлшек", "жөнде", "жоспар", "шара") if is_kk else (
            "что делать", "провер", "ремонт", "запчаст", "чек", "план", "шаг")
        if any(word in q_lower for word in action_words):
            lines.extend([fmeta[f"urgency_{language}"],
                          "**Тексеру тізімі:**" if is_kk else "**Чек-лист ТОиР:**"])
            lines.extend(f"• {step}" for step in fmeta[f"checklist_{language}"])
        elif fact.get("top_deviations"):
            lines.extend(f"• {bullet}" for bullet in expl[f"bullets_{language}"])
            lines.append(fmeta[f"checklist_{language}"][0])
        return self._finish({"answer": "\n".join(lines), "source": "deterministic_grounded"},
                            fact, status, lang=language)
