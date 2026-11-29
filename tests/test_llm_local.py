"""Exercise real numeric checks and fallback paths; only native inference is fake."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import llm.inference_local as local
from llm.guardrail import verify_numeric_grounding


@pytest.fixture
def fact():
    return {
        "asset_id": "M-014", "asset_type": "motor", "asset_type_ru": "Двигатель",
        "asset_type_kk": "Қозғалтқыш", "workshop": "Цех", "date": "2026-11-29",
        "fault_type": "bearing_wear", "risk_7d_pct": 87.4, "load_pct": 64.0,
        "ambient_temp": 15.2, "days_since_repair": 112, "top_deviations": [],
    }


@pytest.fixture(autouse=True)
def isolated_model_discovery(monkeypatch, tmp_path):
    monkeypatch.setattr(local, "REPO_ROOT", tmp_path, raising=False)
    monkeypatch.delenv("LEAFGUARD_DISABLE_LLM", raising=False)


def native_engine(monkeypatch, tmp_path, completions):
    """Fake the slow external boundary while keeping all runtime decisions real."""
    outputs = iter(completions)

    class Native:
        def __init__(self, **kwargs):
            pass

        def create_chat_completion(self, **kwargs):
            value = next(outputs)
            if isinstance(value, Exception):
                raise value
            return {"choices": [{"message": {"role": "assistant", "content": value}}]}

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Native))
    path = tmp_path / "model.gguf"
    path.touch()
    return local.LocalExplainerEngine(path)


def explanation(text="Риск 87.4%", text_kk="Қауіп 87.4%"):
    return json.dumps({"summary_ru": text, "summary_kk": text_kk,
                       "short_ru": text, "short_kk": text_kk}, ensure_ascii=False)


def test_no_model_returns_checked_bilingual_fallback(fact):
    engine = local.LocalExplainerEngine("missing.gguf")
    result = engine.explain_asset(fact)
    assert result["source"] == "deterministic_grounded"
    assert result["grounding_verified"] is True
    assert result["guardrail_status"]["passed"] is True
    assert "87.4" in result["summary_ru"] and "87.4" in result["summary_kk"]
    assert engine.status()["model_available"] is False
    assert engine.status()["response_stats"]["returned_passed"] == 1


def test_returned_response_writes_structured_guardrail_status(fact, caplog):
    import logging

    engine = local.LocalExplainerEngine("missing.gguf")
    with caplog.at_level(logging.INFO, logger=local.LOGGER.name):
        result = engine.explain_asset(fact)
    records = [record for record in caplog.records if hasattr(record, "guardrail_status")]
    assert records
    assert records[-1].guardrail_status["passed"] == result["grounding_verified"]
    assert records[-1].guardrail_status["outcome"] == "fallback"


def test_missing_configured_path_discovers_repository_gguf(monkeypatch, tmp_path, fact):
    output = tmp_path / "llm" / "output"
    output.mkdir(parents=True)
    (output / "local.gguf").touch()
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=lambda **kwargs: object()))
    engine = local.LocalExplainerEngine("missing-config.gguf")
    assert engine.gguf_path == output / "local.gguf"
    assert engine.status()["model_file"] == "local.gguf"
    assert engine.status()["backend_name"].startswith("soup_gguf:")
    assert engine.status()["response_stats"]["returned_pass_rate"] is None


@pytest.mark.parametrize("error", [ImportError("native import unavailable"), RuntimeError("bad model load")])
def test_import_or_load_failure_returns_checked_fallback(monkeypatch, tmp_path, fact, error):
    def cannot_load(**kwargs):
        raise error
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=cannot_load))
    path = tmp_path / "bad.gguf"
    path.touch()
    engine = local.LocalExplainerEngine(path)
    result = engine.explain_asset(fact)
    assert result["grounding_verified"] is True
    assert result["guardrail_status"]["fallback_used"] is True
    assert engine.status()["load_error"]


def test_numeric_rejection_retries_and_accepts_grounded_explanation(monkeypatch, tmp_path, fact):
    engine = native_engine(monkeypatch, tmp_path, [explanation("Риск 9999%"), explanation()])
    result = engine.explain_asset(fact)
    assert result["summary_ru"] == "Риск 87.4%"
    assert result["source"].startswith("soup_gguf:")
    assert result["guardrail_status"]["outcome"] == "retry_passed"
    assert result["guardrail_status"]["attempts"] == 2
    assert engine.status()["response_stats"]["raw_passed"] == 1


def test_repeated_numeric_rejection_uses_real_guarded_fallback(monkeypatch, tmp_path, fact):
    engine = native_engine(monkeypatch, tmp_path, [explanation("Риск 9999%"), explanation("Риск 8888%")])
    result = engine.explain_asset(fact)
    assert result["source"] == "deterministic_grounded"
    assert result["guardrail_status"]["attempts"] == 2
    assert result["guardrail_status"]["passed"] is True
    assert verify_numeric_grounding(result["summary_ru"] + result["summary_kk"], fact)[0]


@pytest.mark.parametrize("lang,question", [("ru", "Что проверить?"), ("kk", "Не тексеру керек?")])
def test_chat_retries_then_returns_checked_language_fallback(monkeypatch, tmp_path, fact, lang, question):
    engine = native_engine(monkeypatch, tmp_path, ["Показатель 9999", "Показатель 8888"])
    result = engine.answer_engineer_question(question, fact, lang)
    assert result["source"] == "deterministic_grounded"
    assert result["guardrail_status"]["attempts"] == 2
    assert result["guardrail_status"]["passed"] is True
    assert ("Мойынтірек" if lang == "kk" else "подшипника") in result["answer"]
    assert verify_numeric_grounding(result["answer"], fact)[0]


@pytest.mark.parametrize("lang,answer", [("ru", "Риск 87.4%. Нужен осмотр."), ("kk", "Қауіп 87.4%. Тексеру қажет.")])
def test_chat_numeric_retry_can_succeed(monkeypatch, tmp_path, fact, lang, answer):
    engine = native_engine(monkeypatch, tmp_path, ["Датчик 9999", answer])
    result = engine.answer_engineer_question("?", fact, lang)
    assert result["answer"] == answer
    assert result["guardrail_status"]["outcome"] == "retry_passed"


@pytest.mark.parametrize("chat", [False, True])
def test_native_generation_exception_never_escapes(monkeypatch, tmp_path, fact, chat):
    engine = native_engine(monkeypatch, tmp_path, [RuntimeError("native generation failed")])
    result = engine.answer_engineer_question("Неге?", fact, "kk") if chat else engine.explain_asset(fact)
    assert result["source"] == "deterministic_grounded"
    assert result["guardrail_status"]["passed"] is True
    assert result["guardrail_status"]["reason"] == "generation_error"


def test_prefer_llm_false_skips_native_for_explanation_and_chat(monkeypatch, tmp_path, fact):
    engine = native_engine(monkeypatch, tmp_path, [AssertionError("must not generate")])
    assert engine.explain_asset(fact, prefer_llm=False)["source"] == "deterministic_grounded"
    assert engine.answer_engineer_question("Что делать?", fact, prefer_llm=False)["source"] == "deterministic_grounded"
    assert engine.status()["response_stats"]["llm_attempts"] == 0


def test_native_completion_is_serialized(monkeypatch, tmp_path, fact):
    active = 0
    overlap = []
    boundary_lock = threading.Lock()

    class Native:
        def __init__(self, **kwargs):
            pass

        def create_chat_completion(self, **kwargs):
            nonlocal active
            with boundary_lock:
                active += 1
                if active > 1:
                    overlap.append(True)
            time.sleep(0.02)
            with boundary_lock:
                active -= 1
            return {"choices": [{"message": {"role": "assistant", "content": explanation()}}]}

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Native))
    path = tmp_path / "native.gguf"
    path.touch()
    engine = local.LocalExplainerEngine(path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: engine.explain_asset(fact), range(4)))
    assert all(item["grounding_verified"] for item in results)
    assert overlap == []


def test_malformed_native_json_falls_back(monkeypatch, tmp_path, fact):
    engine = native_engine(monkeypatch, tmp_path, ["not json"])
    result = engine.explain_asset(fact)
    assert result["source"] == "deterministic_grounded"
    assert result["guardrail_status"]["reason"] == "invalid_response"


def test_ollama_still_uses_guarded_local_path(monkeypatch, fact):
    monkeypatch.setattr(local.httpx, "post", lambda *args, **kwargs: SimpleNamespace(
        status_code=200, json=lambda: {"message": {"content": explanation()}}))
    engine = local.LocalExplainerEngine(ollama_model="existing-local-model")
    result = engine.explain_asset(fact)
    assert result["source"] == "local_ollama:existing-local-model"
    assert result["guardrail_status"]["passed"] is True


def test_disabled_llm_does_not_load_or_generate(monkeypatch, tmp_path, fact):
    monkeypatch.setenv("LEAFGUARD_DISABLE_LLM", "1")
    engine = native_engine(monkeypatch, tmp_path, [AssertionError("must not generate")])
    result = engine.explain_asset(fact)
    assert result["source"] == "deterministic_grounded"
    assert engine.status()["disabled"] is True
    assert engine.status()["response_stats"]["llm_attempts"] == 0


def test_native_offload_failure_retries_on_cpu(monkeypatch, tmp_path, fact):
    class Native:
        def __init__(self, **kwargs):
            if kwargs["n_gpu_layers"] != 0:
                raise RuntimeError("GPU memory unavailable")

        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"role": "assistant", "content": explanation()}}]}

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Native))
    path = tmp_path / "cpu.gguf"
    path.touch()
    engine = local.LocalExplainerEngine(path)
    assert engine.explain_asset(fact)["source"].startswith("soup_gguf:")
    assert engine.status()["acceleration"] == "cpu"


def test_live_eval_selects_distinct_highest_risk_assets():
    import pandas as pd
    from llm.eval_live_gguf import select_high_risk_assets
    rows = pd.DataFrame({"asset_id": ["A", "A", "B", "C"], "risk_7d": [.98, .99, .95, .2]})
    selected = select_high_risk_assets(rows, 2)
    assert list(selected["asset_id"]) == ["A", "B"]
    assert list(selected["risk_7d"]) == [.99, .95]


def test_live_eval_reports_numeric_checks_without_source_rows(monkeypatch, tmp_path):
    import pandas as pd
    from src.schema import ResolvedSchema
    from llm.eval_live_gguf import evaluate_assets, render_markdown

    engine = native_engine(monkeypatch, tmp_path, [explanation(), "Риск 87.4%.", "Қауіп 87.4%."] * 2)
    schema = ResolvedSchema(mapping={"asset_id": "asset_id", "asset_type": "asset_type",
                                    "date": "date", "workshop": "workshop"},
                            fault_classes=["bearing_wear"])
    rows = pd.DataFrame([{"asset_id": aid, "asset_type": "motor", "workshop": "secret-workshop",
                          "date": "2026-11-29", "risk_7d": .874,
                          "display_fault_type": "bearing_wear"} for aid in ("secret-A", "secret-B")])
    report = evaluate_assets(engine, rows, schema)
    assert report["summary"]["response_calls"] == 6
    assert report["summary"]["returned_checks"] == 8
    assert report["summary"]["returned_passed"] == 8
    assert report["summary"]["raw_attempts"] == 6
    assert report["summary"]["fallback_calls"] == 0
    assert report["native_exercised"] is True
    rendered = json.dumps(report, ensure_ascii=False) + render_markdown(report)
    assert "secret-A" not in rendered and "secret-workshop" not in rendered
    assert "summary_ru" not in rendered  # Full generated prose is not a report artifact.


def test_windows_cuda_preload_uses_only_existing_absolute_torch_dlls(monkeypatch, tmp_path):
    directory = tmp_path / "Lib" / "site-packages" / "torch" / "lib"
    directory.mkdir(parents=True)
    names = ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll")
    for name in names:
        (directory / name).touch()
    loaded = []
    monkeypatch.setattr(local, "sys", SimpleNamespace(platform="win32", prefix=str(tmp_path)), raising=False)
    monkeypatch.setattr(local.ctypes, "WinDLL", lambda path: loaded.append(path) or object(), raising=False)
    handles = local._preload_windows_cuda()
    assert len(handles) == 3
    assert loaded == [str(directory / name) for name in names]


def test_windows_cuda_preload_is_noop_on_other_platforms(monkeypatch):
    monkeypatch.setattr(local, "sys", SimpleNamespace(platform="linux"), raising=False)
    assert local._preload_windows_cuda() == []


def test_live_eval_direct_script_runs_from_any_working_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / "llm" / "eval_live_gguf.py"
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "--sample-size" in result.stdout


@pytest.mark.parametrize("chat", [False, True])
def test_overflow_rejection_diagnostics_are_strict_json_serializable(monkeypatch, tmp_path, fact, chat):
    outputs = ["Температура 1e999", "Температура 1e999"] if chat else [
        explanation("Температура 1e999"), explanation("Температура 1e999")]
    engine = native_engine(monkeypatch, tmp_path, outputs)
    result = engine.answer_engineer_question("Что проверить?", fact) if chat else engine.explain_asset(fact)
    assert result["source"] == "deterministic_grounded"
    assert result["guardrail_status"]["attempts"] == 2
    assert result["guardrail_status"]["passed"] is True
    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert '"numeric_rejection"' in serialized


def test_chat_rejects_raw_json_and_falls_back_cleanly(monkeypatch, tmp_path, fact):
    bad_json = '{"repair_recommendation": 2, "reasoning": "Қауіп 87.4%"}'
    engine = native_engine(monkeypatch, tmp_path, [bad_json, bad_json])
    result = engine.answer_engineer_question("Бригада нені тексеруі керек?", fact, "kk")
    assert result["source"] == "deterministic_grounded"
    assert result["guardrail_status"]["attempts"] == 2
    assert not result["answer"].lstrip().startswith("{")
    assert "Мойынтірек" in result["answer"]


def test_chat_rejects_wrong_language_for_kazakh_question(monkeypatch, tmp_path, fact):
    russian_reply = "Риск 87.4%. Требуется проверка подшипника."
    kazakh_reply = "Қауіп 87.4%. Мойынтіректі тексеру қажет."
    engine = native_engine(monkeypatch, tmp_path, [russian_reply, kazakh_reply])
    result = engine.answer_engineer_question("Бригада нені тексеруі керек?", fact, "kk")
    assert result["answer"] == kazakh_reply
    assert result["guardrail_status"]["outcome"] == "retry_passed"


def test_chat_rejects_cjk_leak_in_explanation_and_chat(monkeypatch, tmp_path, fact):
    engine = native_engine(monkeypatch, tmp_path, ["Риск 87.4% 轴承需要检查", "Риск 87.4% 轴承需要检查"])
    result = engine.answer_engineer_question("Что проверить?", fact, "ru")
    assert result["source"] == "deterministic_grounded"
    assert "轴承" not in result["answer"]
