"""LeafGuard Telegram Shift-Engineer Bot (aiogram 3).

Usage:
    set TELEGRAM_BOT_TOKEN=<token from @BotFather>
    python -m app.tg_bot
"""
from __future__ import annotations

import asyncio
import io
import os
from datetime import date as calendar_date
from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from aiogram import Bot, Dispatcher, F, Router, types
from aiogram.filters import Command
from aiogram.types import BufferedInputFile, InlineKeyboardButton, InlineKeyboardMarkup

from app.backend import STATE, get_asset_detail, get_overview


def _text_units(value: str) -> int:
    """Count UTF-16 units to keep emoji within conservative Telegram limits."""
    return len(value.encode("utf-16-le")) // 2


def _clip_text(value: str, limit: int) -> str:
    if _text_units(value) <= limit:
        return value
    chars = []
    used = 0
    for char in value:
        width = _text_units(char)
        if used + width > limit - 1:
            break
        chars.append(char)
        used += width
    return "".join(chars) + "…"


def _bounded_html(template: str, values: dict, limit: int) -> str:
    """Shorten plain values before escaping; template tags always stay complete.

    Bounding the encoded source is conservative: Telegram's parsed text is never
    longer. Keeping every field also preserves both languages in long captions.
    """
    fields = {key: _clip_text(str(value), limit) for key, value in values.items()}
    while True:
        rendered = template.format(**{key: escape(value) for key, value in fields.items()})
        excess = _text_units(rendered) - limit
        if excess <= 0:
            return rendered
        # Reduce the largest escaped field gradually so one long language does
        # not consume the other language's entire share of the caption.
        longest = max(fields, key=lambda key: _text_units(escape(fields[key])))
        length = _text_units(fields[longest])
        remaining = max(1, length - min(excess, max(1, length // 4)))
        fields[longest] = _clip_text(fields[longest], remaining)


def _format_asset_caption(detail: dict, detailed: bool = False) -> str:
    fact, expl = detail["fact"], detail["explanation"]
    values = {
        "asset_id": fact["asset_id"], "date": fact["date"], "risk": fact["risk_7d_pct"],
        "summary_ru": expl["summary_ru"], "summary_kk": expl["summary_kk"],
    }
    if detailed:
        checklist = expl.get("checklist_ru") or []
        values.update(
            asset_type_ru=fact["asset_type_ru"], asset_type_kk=fact["asset_type_kk"],
            workshop=fact["workshop"], urgency=expl.get("urgency_ru", "—"),
            first_step=checklist[0] if checklist else "—",
        )
        template = (
            "🔧 <b>{asset_id}</b> ({asset_type_ru} / {asset_type_kk}, {workshop})\n"
            "📅 {date} | Риск 7д: <b>{risk}%</b>\n\n"
            "🇷🇺 <b>RU:</b> {summary_ru}\n🇰🇿 <b>KZ:</b> {summary_kk}\n\n"
            "⚡ <b>Срочность / Жеделдігі:</b> {urgency}\n✅ <b>Шаг 1:</b> {first_step}"
        )
    else:
        template = (
            "🔧 <b>{asset_id}</b> ({date}) — Риск: <b>{risk}%</b>\n"
            "🇷🇺 {summary_ru}\n🇰🇿 {summary_kk}"
        )
    return _bounded_html(template, values, 1024)


def _selected_date(value: str | None) -> str:
    if value is not None:
        try:
            if calendar_date.fromisoformat(value).isoformat() != value:
                raise ValueError
        except ValueError:
            raise ValueError("Неверная дата. Используйте YYYY-MM-DD.") from None
    STATE.ensure_loaded()
    frame = STATE.ui_df
    if frame is None or frame.empty or "date" not in frame:
        raise ValueError("Нет данных для диагностики / Диагностикаға арналған деректер жоқ.")
    dates = sorted(frame["date"].dropna().astype(str).unique().tolist())
    if not dates:
        raise ValueError("Нет данных для диагностики / Диагностикаға арналған деректер жоқ.")
    if value is not None and value not in dates:
        raise ValueError(f"Нет данных на дату {value}.")
    return value if value is not None else dates[-1]


def _error_text(error: Exception) -> str:
    return str(getattr(error, "detail", error))


def _render_asset_chart_png(detail: dict) -> bytes:
    fact = detail["fact"]
    hist = detail["history"]
    dates = hist["dates"]
    sensors = hist["sensors"]

    # Pick the top 2 most deviated sensors present in history
    top_roles = [d["role"] for d in fact["top_deviations"] if d["role"] in sensors][:2]
    if not top_roles:
        top_roles = list(sensors.keys())[:2]

    n_plots = max(1, len(top_roles))
    fig, axes = plt.subplots(n_plots, 1, figsize=(8.2, 3.1 * n_plots), sharex=True, dpi=130)
    if n_plots == 1:
        axes = [axes]

    try:
        x = np.arange(len(dates))
        repair_set = set(hist.get("repair_dates", []))
        for ax, role in zip(axes, top_roles):
            s = sensors[role]
            ax.plot(x, s["actual"], color="#ef4444", linewidth=2.2, label=f"Факт ({s['unit']})")
            ax.plot(x, s["expected"], color="#06b6d4", linestyle="--", linewidth=1.8, label="Норма при нагрузке")
            for idx, d in enumerate(dates):
                if d in repair_set:
                    ax.axvline(idx, color="#10b981", linestyle=":", linewidth=1.5, alpha=0.85)
            ax.set_title(f"{s['name_ru']} / {s['name_kk']}", fontsize=10, fontweight="bold")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper left", fontsize=8)

        if not top_roles:
            axes[0].text(0.5, 0.5, "Нет данных датчиков / Датчик деректері жоқ", ha="center", va="center")
        step = max(1, len(dates) // 6)
        axes[-1].set_xticks(x[::step])
        axes[-1].set_xticklabels([dates[i][5:] for i in range(0, len(dates), step)], fontsize=8)
        fig.suptitle(
            f"{fact['asset_id']} • Risk {fact['risk_7d_pct']}% • {fact['fault_type']} ({fact['date']})",
            fontsize=11,
            fontweight="bold",
        )
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        return buf.getvalue()
    finally:
        plt.close(fig)


async def cmd_start(msg: types.Message) -> None:
    await msg.answer(
        "🛡️ <b>LeafGuard Predictive Maintenance Bot</b>\n\n"
        "Команды / Командалар:\n"
        "• <code>/top</code> — Топ-10 рискованных агрегатов на последнюю дату\n"
        "• <code>/top YYYY-MM-DD</code> — Топ-10 на выбранную дату\n"
        "• <code>/asset M-014</code> — Карточка конкретного агрегата\n\n"
        "Все числа вычислены локальной ML-моделью без внешних API.",
        parse_mode="HTML",
    )


async def cmd_top(msg: types.Message) -> None:
    try:
        parts = (msg.text or "").split()
        if len(parts) > 2:
            raise ValueError("Использование: /top [YYYY-MM-DD]")
        date_arg = _selected_date(parts[1] if len(parts) > 1 else None)
        ov = get_overview(date=date_arg, workshop="ALL", asset_type="ALL", top_k=10)
        lines = [
            _bounded_html(
                "📅 <b>Сводка рисков на {date}</b>\n"
                "🔴 Критичных: <b>{critical}</b> | 🟠 Повышенных: <b>{elevated}</b>\n",
                {"date": ov["date"], "critical": ov["kpis"]["critical_count"], "elevated": ov["kpis"]["elevated_count"]},
                200,
            ),
        ]
        kb_rows = []
        row_btns = []
        for item in ov["top_assets"][:10]:
            ico = "🔴" if item["severity"] == "critical" else ("🟠" if item["severity"] == "elevated" else "🟢")
            lines.append(
                _bounded_html(
                    "{rank}. {icon} <b>{asset_id}</b> ({workshop}) — <b>{risk_7d_pct}%</b>\n"
                    "   <i>{fault_name_ru} / {fault_name_kk}</i>\n   RU: {short_ru}\n   KZ: {short_kk}",
                    {"icon": ico, **{key: item[key] for key in (
                        "rank", "asset_id", "workshop", "risk_7d_pct", "fault_name_ru",
                        "fault_name_kk", "short_ru", "short_kk",
                    )}},
                    380,
                )
            )
            callback = f"asset|{item['asset_id']}|{ov['date']}"
            if "|" not in str(item["asset_id"]) and len(callback.encode("utf-8")) <= 64:
                row_btns.append(
                    InlineKeyboardButton(
                        text=_clip_text(f"#{item['rank']} {item['asset_id']} ({item['risk_7d_pct']}%)", 100),
                        callback_data=callback,
                    )
                )
            if len(row_btns) == 2:
                kb_rows.append(row_btns)
                row_btns = []
        if row_btns:
            kb_rows.append(row_btns)
        if not ov["top_assets"]:
            lines.append("Нет данных для выбранной даты / Таңдалған күнге деректер жоқ.")
    except Exception as error:
        await msg.answer(f"Не удалось загрузить сводку: {_error_text(error)}")
        return

    await msg.answer(
        "\n".join(lines),
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(inline_keyboard=kb_rows) if kb_rows else None,
    )


async def cb_asset(cq: types.CallbackQuery) -> None:
    parts = (cq.data or "").split("|")
    if len(parts) != 3 or parts[0] != "asset" or not parts[1] or not parts[2]:
        await cq.answer("Некорректная кнопка. Обновите /top.", show_alert=True)
        return
    if cq.message is None or isinstance(cq.message, types.InaccessibleMessage):
        await cq.answer("Сообщение недоступно. Обновите /top.", show_alert=True)
        return
    await cq.answer("Загружаю диагностику...")
    try:
        _, aid, date_arg = parts
        dt = _selected_date(date_arg)
        detail = get_asset_detail(asset_id=aid, date=dt, window=35, use_llm=True)
        png = _render_asset_chart_png(detail)
        caption = _format_asset_caption(detail, detailed=True)
    except Exception as error:
        await cq.message.answer(f"Не удалось загрузить диагностику: {_error_text(error)}")
        return
    await cq.message.answer_photo(
        photo=BufferedInputFile(png, filename=f"{aid}_{dt}.png"), caption=caption, parse_mode="HTML",
    )


async def cmd_asset(msg: types.Message) -> None:
    parts = (msg.text or "").split()
    if len(parts) not in (2, 3):
        await msg.answer("Использование: /asset M-014 [YYYY-MM-DD]")
        return
    try:
        aid = parts[1].strip()
        dt = _selected_date(parts[2] if len(parts) > 2 else None)
        detail = get_asset_detail(asset_id=aid, date=dt, window=35, use_llm=True)
        png = _render_asset_chart_png(detail)
        caption = _format_asset_caption(detail)
    except Exception as error:
        await msg.answer(f"Не удалось загрузить диагностику: {_error_text(error)}")
        return
    await msg.answer_photo(
        photo=BufferedInputFile(png, filename=f"{aid}_{dt}.png"), caption=caption, parse_mode="HTML",
    )


def build_router() -> Router:
    """Construct routing without a token, polling, or loading local artifacts."""
    router = Router(name="leafguard")
    router.message.register(cmd_start, Command("start", "help"))
    router.message.register(cmd_top, Command("top"))
    router.message.register(cmd_asset, Command("asset"))
    router.callback_query.register(cb_asset, F.data.startswith("asset|"))
    return router


async def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN environment variable before starting the Telegram bot.")

    STATE.load()
    STATE.ensure_loaded()
    bot = Bot(token=token)
    try:
        dp = Dispatcher()
        dp.include_router(build_router())
        print("[tg_bot] LeafGuard Telegram bot started.")
        await dp.start_polling(bot, close_bot_session=False)
    finally:
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
