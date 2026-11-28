"""LeafGuard Telegram Shift-Engineer Bot (aiogram 3).

Usage:
    set TELEGRAM_BOT_TOKEN=<token from @BotFather>
    python -m app.tg_bot
"""
from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import Command
from aiogram.types import BufferedInputFile, InlineKeyboardButton, InlineKeyboardMarkup

from app.backend import STATE, get_asset_detail, get_overview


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

    step = max(1, len(dates) // 6)
    axes[-1].set_xticks(x[::step])
    axes[-1].set_xticklabels([dates[i][5:] for i in range(0, len(dates), step)], fontsize=8)
    fig.suptitle(
        f"{fact['asset_id']} • Risk {fact['risk_7d_pct']}% • {fact['fault_type']} ({fact['date']})",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


async def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN environment variable before starting the Telegram bot.")

    STATE.load()
    STATE.ensure_loaded()
    bot = Bot(token=token)
    dp = Dispatcher()

    @dp.message(Command("start", "help"))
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

    @dp.message(Command("top"))
    async def cmd_top(msg: types.Message) -> None:
        parts = (msg.text or "").split()
        date_arg = parts[1] if len(parts) > 1 else None
        ov = get_overview(date=date_arg, workshop="ALL", asset_type="ALL", top_k=10)
        lines = [
            f"📅 <b>Сводка рисков на {ov['date']}</b>",
            f"🔴 Критичных: <b>{ov['kpis']['critical_count']}</b> | 🟠 Повышенных: <b>{ov['kpis']['elevated_count']}</b>",
            "",
        ]
        kb_rows = []
        row_btns = []
        for item in ov["top_assets"]:
            ico = "🔴" if item["severity"] == "critical" else ("🟠" if item["severity"] == "elevated" else "🟢")
            lines.append(
                f"{item['rank']}. {ico} <b>{item['asset_id']}</b> ({item['workshop']}) — <b>{item['risk_7d_pct']}%</b>\n"
                f"   <i>{item['fault_name_ru']} / {item['fault_name_kk']}</i>\n"
                f"   RU: {item['short_ru']}\n"
                f"   KZ: {item['short_kk']}"
            )
            row_btns.append(
                InlineKeyboardButton(
                    text=f"#{item['rank']} {item['asset_id']} ({item['risk_7d_pct']}%)",
                    callback_data=f"asset|{item['asset_id']}|{ov['date']}",
                )
            )
            if len(row_btns) == 2:
                kb_rows.append(row_btns)
                row_btns = []
        if row_btns:
            kb_rows.append(row_btns)

        await msg.answer(
            "\n".join(lines),
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=kb_rows),
        )

    @dp.callback_query(F.data.startswith("asset|"))
    async def cb_asset(cq: types.CallbackQuery) -> None:
        _, aid, dt = (cq.data or "").split("|", 2)
        await cq.answer("Загружаю диагностику...")
        detail = get_asset_detail(asset_id=aid, date=dt, window=35, use_llm=True)
        fact = detail["fact"]
        expl = detail["explanation"]
        png = _render_asset_chart_png(detail)
        caption = (
            f"🔧 <b>{fact['asset_id']}</b> ({fact['asset_type_ru']} / {fact['asset_type_kk']}, {fact['workshop']})\n"
            f"📅 {fact['date']} | Риск 7д: <b>{fact['risk_7d_pct']}%</b>\n\n"
            f"🇷🇺 <b>RU:</b> {expl['summary_ru']}\n"
            f"🇰🇿 <b>KZ:</b> {expl['summary_kk']}\n\n"
            f"⚡ <b>Срочность / Жеделдігі:</b> {expl['urgency_ru']}\n"
            f"✅ <b>Шаг 1:</b> {expl['checklist_ru'][0]}"
        )
        await cq.message.answer_photo(
            photo=BufferedInputFile(png, filename=f"{aid}_{dt}.png"),
            caption=caption[:1024],
            parse_mode="HTML",
        )

    @dp.message(Command("asset"))
    async def cmd_asset(msg: types.Message) -> None:
        parts = (msg.text or "").split()
        if len(parts) < 2:
            await msg.answer("Использование: /asset M-014 [YYYY-MM-DD]")
            return
        aid = parts[1].strip()
        dates = sorted(STATE.ui_df["date"].unique().tolist())
        dt = parts[2].strip() if len(parts) > 2 else dates[-1]
        try:
            detail = get_asset_detail(asset_id=aid, date=dt, window=35, use_llm=True)
        except Exception as e:
            await msg.answer(f"Агрегат не найден: {e}")
            return
        png = _render_asset_chart_png(detail)
        fact = detail["fact"]
        expl = detail["explanation"]
        caption = (
            f"🔧 <b>{fact['asset_id']}</b> ({fact['date']}) — Риск: <b>{fact['risk_7d_pct']}%</b>\n"
            f"🇷🇺 {expl['summary_ru']}\n🇰🇿 {expl['summary_kk']}"
        )
        await msg.answer_photo(
            photo=BufferedInputFile(png, filename=f"{aid}_{dt}.png"),
            caption=caption[:1024],
            parse_mode="HTML",
        )

    print("[tg_bot] LeafGuard Telegram bot started.")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
