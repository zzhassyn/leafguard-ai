"""Telegram presentation and handlers run offline, with real local diagnostics."""
from __future__ import annotations

from copy import deepcopy
from html import unescape
from types import SimpleNamespace
from xml.etree import ElementTree

import pandas as pd
import pytest

from app import backend, tg_bot
from llm.inference_local import LocalExplainerEngine
from src.schema import ResolvedSchema


class FakeMessage:
    def __init__(self, text: str | None = None):
        self.text = text
        self.answers: list[dict] = []
        self.photos: list[dict] = []

    async def answer(self, text: str, **kwargs):
        self.answers.append({"text": text, **kwargs})

    async def answer_photo(self, **kwargs):
        self.photos.append(kwargs)


class FakeCallbackQuery:
    def __init__(self, data: str | None, message=None):
        self.data = data
        self.message = message
        self.answers: list[dict] = []

    async def answer(self, text: str = "", **kwargs):
        self.answers.append({"text": text, **kwargs})


def finish(coroutine):
    """Run handlers whose fake Telegram I/O completes without an event loop/socket."""
    try:
        coroutine.send(None)
    except StopIteration as result:
        return result.value
    finally:
        coroutine.close()
    pytest.fail("Offline handler unexpectedly waited for external I/O")


def assert_telegram_html(text: str, limit: int = 4096):
    # ElementTree rejects both incomplete entities and unbalanced HTML tags.
    root = ElementTree.fromstring(f"<message>{text}</message>")
    assert all(node.tag in {"message", "b", "i", "code"} for node in root.iter())
    assert len("".join(root.itertext()).encode("utf-16-le")) // 2 <= limit


@pytest.fixture(autouse=True)
def no_telegram_token(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("LEAFGUARD_DISABLE_LLM", "1")


@pytest.fixture
def dashboard(monkeypatch):
    """Synthetic memory-only artifacts: backend and chart rendering stay real."""
    state = backend.AppState()
    state.schema = ResolvedSchema(
        mapping={role: role for role in (
            "asset_id", "date", "asset_type", "workshop", "bearing_temp_mean", "days_since_repair",
        )},
        fault_classes=["bearing_wear"],
    )
    state.cfg = {"ui": {"risk_high_threshold": 0.65, "risk_medium_threshold": 0.3}}
    state.explainer = LocalExplainerEngine()
    state.ui_df = pd.DataFrame([
        {"asset_id": asset, "date": date, "asset_type": "motor", "workshop": "Цех <A>&B",
         "risk_7d": risk, "display_fault_type": "bearing_wear", "bearing_temp_mean": temperature,
         "exp__bearing_temp_mean": 40.0, "days_since_repair": index}
        for asset, risk in [("M-014", 0.88), ("M-015", 0.45), ("M-016", 0.12)]
        for index, (date, temperature) in enumerate([("2025-01-09", 45.0), ("2025-01-10", 51.0)])
    ])
    monkeypatch.setattr(backend, "STATE", state)
    monkeypatch.setattr(tg_bot, "STATE", state)
    return state


def test_start_explains_both_commands_without_starting_bot():
    message = FakeMessage("/start")
    finish(tg_bot.cmd_start(message))
    assert "/top" in message.answers[0]["text"]
    assert "/asset M-014" in message.answers[0]["text"]
    assert message.answers[0]["parse_mode"] == "HTML"
    assert_telegram_html(message.answers[0]["text"])


@pytest.mark.parametrize("text, expected_date", [("/top", "2025-01-10"), ("/top 2025-01-09", "2025-01-09")])
def test_top_uses_selected_date_shows_ranked_risks_and_bilingual_diagnosis(dashboard, text, expected_date):
    message = FakeMessage(text)
    finish(tg_bot.cmd_top(message))
    answer = message.answers[0]
    assert expected_date in answer["text"]
    assert "88.0%" in answer["text"]
    assert "RU:" in answer["text"] and "KZ:" in answer["text"]
    assert "Цех &lt;A&gt;&amp;B" in answer["text"]
    assert "🔴" in answer["text"] and "🟠" in answer["text"] and "🟢" in answer["text"]
    rows = answer["reply_markup"].inline_keyboard
    assert [len(row) for row in rows] == [2, 1]
    assert rows[0][0].callback_data == f"asset|M-014|{expected_date}"
    assert rows[-1][0].callback_data == f"asset|M-016|{expected_date}"
    assert_telegram_html(answer["text"])


@pytest.mark.parametrize("text", ["/top nonsense", "/top 2025-02-30", "/top 2024-01-01", "/top <bad>&"])
def test_top_rejects_invalid_or_unavailable_date_without_showing_another_date(dashboard, text):
    message = FakeMessage(text)
    finish(tg_bot.cmd_top(message))
    assert message.answers and not message.photos
    assert "Сводка рисков" not in message.answers[0]["text"]


def test_top_bounds_long_artifact_strings_and_skips_oversize_callback_data(dashboard):
    dashboard.ui_df.loc[dashboard.ui_df.asset_id == "M-014", "asset_id"] = "M-<tag>&" + "я" * 80
    dashboard.ui_df["workshop"] = "<цех>&" * 1000
    message = FakeMessage("/top")
    finish(tg_bot.cmd_top(message))
    answer = message.answers[0]
    assert "&lt;tag&gt;&amp;" in answer["text"]
    assert_telegram_html(answer["text"])
    assert all(len(button.callback_data.encode("utf-8")) <= 64
               for row in answer["reply_markup"].inline_keyboard for button in row)


@pytest.mark.parametrize("command", ["/top", "/asset M-014"])
def test_empty_dashboard_returns_actionable_text(dashboard, command):
    dashboard.ui_df = dashboard.ui_df.iloc[:0]
    message = FakeMessage(command)
    finish(tg_bot.cmd_top(message) if command == "/top" else tg_bot.cmd_asset(message))
    assert message.answers and not message.photos
    assert "данных" in message.answers[0]["text"].lower()


def test_asset_command_requires_an_identifier():
    message = FakeMessage("/asset")
    finish(tg_bot.cmd_asset(message))
    assert "/asset" in message.answers[0]["text"]
    assert not message.photos


@pytest.mark.parametrize("command, expected_date", [("/asset M-014", "2025-01-10"), ("/asset M-014 2025-01-09", "2025-01-09")])
def test_asset_command_renders_real_png_with_bilingual_html_caption(dashboard, command, expected_date):
    message = FakeMessage(command)
    finish(tg_bot.cmd_asset(message))
    photo = message.photos[0]
    assert photo["photo"].data.startswith(b"\x89PNG\r\n\x1a\n")
    assert photo["photo"].filename == f"M-014_{expected_date}.png"
    assert "M-014" in photo["caption"] and expected_date in photo["caption"]
    assert "🇷🇺" in photo["caption"] and "🇰🇿" in photo["caption"]
    assert photo["parse_mode"] == "HTML"
    assert_telegram_html(photo["caption"], 1024)
    assert tg_bot.plt.get_fignums() == []


@pytest.mark.parametrize("command", ["/asset missing", "/asset M-014 bad-date", "/asset M-014 2025-02-30"])
def test_missing_asset_or_bad_date_gets_text_response(dashboard, command):
    message = FakeMessage(command)
    finish(tg_bot.cmd_asset(message))
    assert message.answers and not message.photos
    assert message.answers[0]["text"]


def test_callback_renders_diagnostics_and_first_step_with_real_chart(dashboard):
    message = FakeMessage()
    query = FakeCallbackQuery("asset|M-014|2025-01-09", message)
    finish(tg_bot.cb_asset(query))
    assert query.answers
    photo = message.photos[0]
    assert photo["photo"].data.startswith(b"\x89PNG\r\n\x1a\n")
    assert "2025-01-09" in photo["caption"]
    assert "Шаг 1" in photo["caption"]
    assert "Цех &lt;A&gt;&amp;B" in photo["caption"]
    assert_telegram_html(photo["caption"], 1024)


@pytest.mark.parametrize("data", [None, "", "asset|", "asset|M-014", "asset||2025-01-10", "asset|M-014|bad", "asset|M-014|2025-01-10|extra"])
def test_malformed_callback_is_acknowledged_without_photo(dashboard, data):
    message = FakeMessage()
    query = FakeCallbackQuery(data, message)
    finish(tg_bot.cb_asset(query))
    assert query.answers
    assert not message.photos


def test_callback_missing_asset_does_not_raise(dashboard):
    message = FakeMessage()
    query = FakeCallbackQuery("asset|missing|2025-01-10", message)
    finish(tg_bot.cb_asset(query))
    assert query.answers
    assert message.answers and not message.photos


def test_callback_without_accessible_message_is_acknowledged(dashboard):
    query = FakeCallbackQuery("asset|M-014|2025-01-10")
    finish(tg_bot.cb_asset(query))
    assert query.answers


@pytest.mark.parametrize("detailed", [False, True])
def test_caption_truncates_untrusted_text_without_cutting_tags_or_entities(dashboard, detailed):
    detail = deepcopy(backend.get_asset_detail("M-014", "2025-01-10", window=35, use_llm=False))
    detail["fact"]["asset_id"] = 'M-<script>&"'
    detail["explanation"]["summary_ru"] = "Датчик <вибрации> & 😃 " * 200
    detail["explanation"]["summary_kk"] = "Діріл <датчигі> & 😃 " * 200
    detail["explanation"]["checklist_ru"] = []
    caption = tg_bot._format_asset_caption(detail, detailed=detailed)
    assert "M-&lt;script&gt;&amp;" in caption
    assert "🇷🇺" in caption and "🇰🇿" in caption
    assert "<script>" not in caption
    assert_telegram_html(caption, 1024)
    assert "Датчик" in unescape(caption) and "Діріл" in unescape(caption)


def test_render_chart_without_deviations_or_sensors_produces_png(dashboard):
    detail = backend.get_asset_detail("M-014", "2025-01-10", window=35, use_llm=False)
    detail["fact"]["top_deviations"] = []
    assert tg_bot._render_asset_chart_png(detail).startswith(b"\x89PNG\r\n\x1a\n")
    detail["history"] = {"dates": [], "sensors": {}, "repair_dates": []}
    assert tg_bot._render_asset_chart_png(detail).startswith(b"\x89PNG\r\n\x1a\n")
    assert tg_bot.plt.get_fignums() == []


def test_main_without_token_explains_configuration():
    with pytest.raises(SystemExit, match="TELEGRAM_BOT_TOKEN"):
        finish(tg_bot.main())


def test_main_closes_bot_session_when_polling_fails(dashboard, monkeypatch):
    events = []

    async def close():
        events.append("closed")

    async def fail_polling(self, bot, **kwargs):
        events.append("polling")
        raise RuntimeError("offline polling stopped")

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "offline-token-placeholder")
    monkeypatch.setattr(dashboard, "load", lambda: None)
    monkeypatch.setattr(tg_bot, "Bot", lambda **kwargs: SimpleNamespace(session=SimpleNamespace(close=close)))
    monkeypatch.setattr(tg_bot.Dispatcher, "start_polling", fail_polling)
    with pytest.raises(RuntimeError, match="offline polling stopped"):
        finish(tg_bot.main())
    assert events == ["polling", "closed"]
