"""Integration tests for FastAPI backend endpoints (fast, zero-socket sandbox-safe)."""
from __future__ import annotations

from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from app.backend import (
    STATE,
    ChatRequest,
    engineer_chat,
    get_asset_detail,
    get_meta,
    get_overview,
    index,
    printable_work_order,
)


@pytest.fixture(autouse=True)
def keep_api_tests_independent_of_native_weights(monkeypatch):
    monkeypatch.setenv("LEAFGUARD_DISABLE_LLM", "1")


def test_health_reports_backend_without_requiring_ui_artifacts(monkeypatch):
    from app import backend

    fresh = backend.AppState()
    monkeypatch.setattr(backend, "STATE", fresh)
    assert hasattr(backend, "get_health")
    status = backend.get_health()
    assert status["status"] == "not_ready"
    assert status["artifacts_ready"] is False
    assert status["ai_backend"]["backend_name"] == "deterministic_grounded"
    assert status["ai_backend"]["response_stats"]["returned_pass_rate"] is None
    assert fresh.explainer is None
    assert any(route.path == "/api/health" for route in backend.app.routes)


def test_overview_and_meta_expose_current_backend_status(monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    from app import backend
    from src.schema import ResolvedSchema
    from src.explain import render_deterministic_bilingual_explanation

    status = {"backend_name": "soup_gguf:demo.gguf", "display_label": "Local Soup Qwen2.5-3B RU/KZ (GGUF)",
              "model_available": True, "numeric_guardrail": True,
              "response_stats": {"total": 0, "returned_pass_rate": None}}
    state = backend.AppState()
    state.cfg = {"ui": {}}
    state.ui_df = pd.DataFrame([{"asset_id": "test", "asset_type": "motor", "workshop": "A", "date": "2025-01-01", "risk_7d": .8, "display_fault_type": "bearing_wear"}])
    state.schema = ResolvedSchema(mapping={"asset_id": "asset_id", "asset_type": "asset_type", "workshop": "workshop", "date": "date"}, fault_classes=["bearing_wear"])
    state.explainer = SimpleNamespace(backend_name=status["backend_name"], status=lambda: dict(status),
                                     explain_asset=lambda fact, **kwargs: render_deterministic_bilingual_explanation(fact))
    monkeypatch.setattr(backend, "STATE", state)
    overview = backend.get_overview(date="2025-01-01", workshop="ALL", asset_type="ALL", top_k=10)
    assert overview["ai_backend"]["backend_name"] == status["backend_name"]
    assert overview["ai_backend"]["response_stats"]["returned_pass_rate"] is None
    assert backend.get_meta()["ai_backend"]["backend_name"] == status["backend_name"]
    assert backend.get_health()["status"] == "ready"


def test_lifespan_loads_state_before_serving_requests(tmp_path, monkeypatch) -> None:
    import inspect
    from app import backend

    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"paths:\n  artifacts_dir: '{tmp_path.as_posix()}'\nseed: 123\n", encoding="utf-8")
    monkeypatch.setenv("LEAFGUARD_CONFIG", str(config_path))
    monkeypatch.setenv("LEAFGUARD_ARTIFACTS", str(tmp_path))
    fresh_state = backend.AppState()
    monkeypatch.setattr(backend, "STATE", fresh_state)

    # Exercise FastAPI lifespan context directly without opening loopback sockets
    ctx = backend.app.router.lifespan_context(backend.app)
    gen = ctx.__aenter__()
    if inspect.isawaitable(gen):
        # Drive single-step coroutine cleanly without ProactorEventLoop socketpair
        try:
            gen.send(None)
        except StopIteration:
            pass
    assert fresh_state.cfg["seed"] == 123
    assert fresh_state.explainer is not None
    assert index().status_code == 200


def test_dashboard_api_endpoints_when_artifacts_ready() -> None:
    if not (Path("artifacts") / "ui_bundle.parquet").exists():
        return

    STATE.load()

    home_resp = index()
    assert home_resp.status_code == 200
    assert "LeafGuard Predictive Maintenance" in home_resp.body.decode("utf-8")

    meta = get_meta()
    assert len(meta["dates"]) > 0
    sel_date = meta["default_date"]

    ov = get_overview(date=sel_date, workshop="ALL", asset_type="ALL", top_k=10)
    assert len(ov["top_assets"]) > 0
    first_asset = ov["top_assets"][0]["asset_id"]
    assert ov["top_assets"][0]["short_ru"]
    assert ov["top_assets"][0]["short_kk"]

    det = get_asset_detail(asset_id=first_asset, date=sel_date, window=30, use_llm=False)
    assert det["explanation"]["summary_ru"]
    assert det["explanation"]["summary_kk"]
    assert len(det["history"]["dates"]) > 0

    ch = engineer_chat(
        ChatRequest(asset_id=first_asset, date=sel_date, question="Бригада нені тексеруі керек?", lang="kk")
    )
    assert ch["grounding_verified"] is True
    assert len(ch["answer"]) > 20

    rep = printable_work_order(asset_id=first_asset, date=sel_date)
    assert rep.status_code == 200
    assert "НАРЯД НА ПРЕДИКТИВНЫЙ ОСМОТР" in rep.body.decode("utf-8")
    assert "Болжам күні" not in rep.body.decode("utf-8")

    kk_report = printable_work_order(asset_id=first_asset, date=sel_date, lang="kk").body.decode("utf-8")
    assert '<html lang="kk">' in kk_report
    assert "Болжам күні" in kk_report
    assert "Бригаданың тексеру тізімі" in kk_report
    assert "Дата прогноза" not in kk_report
