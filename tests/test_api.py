"""Integration tests for FastAPI backend endpoints (fast, zero-socket sandbox-safe)."""
from __future__ import annotations

from pathlib import Path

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
