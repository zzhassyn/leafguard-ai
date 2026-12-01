"""Build the LeafGuard AI 9-slide Executive Deck in both native .pptx and standalone .html.

Design system:
- Cover (Slide 1) & Closing (Slide 9): Deep Graphite #09090B
- Content Slides (Slides 2-8): Clean Architectural Light #FAFAFA
- Typography: Manrope (display/UI) + JetBrains Mono (metrics/IDs/dates/tables)
- Single accent: #0F766E (light) / #14B8A6 (dark), muted #C23B2B strictly for critical risk signals
- Hard constraint: <= 45 words per slide, assertion headlines with numbers, zero emojis/AI slop
"""
from __future__ import annotations

import base64
import html
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SHOTS = DOCS / "screenshots"
CHARTS = DOCS / "charts"

FONT_SANS = "Manrope"
FONT_MONO = "JetBrains Mono"

C_DARK_BG = RGBColor(0x09, 0x09, 0x0B)
C_DARK_SURFACE = RGBColor(0x14, 0x14, 0x17)
C_DARK_LINE = RGBColor(0x27, 0x27, 0x2A)
C_DARK_INK = RGBColor(0xFA, 0xFA, 0xFA)
C_DARK_MUTED = RGBColor(0xA1, 0xA1, 0xAA)
C_DARK_ACCENT = RGBColor(0x14, 0xB8, 0xA6)

C_LIGHT_BG = RGBColor(0xFA, 0xFA, 0xFA)
C_LIGHT_SURFACE = RGBColor(0xFF, 0xFF, 0xFF)
C_LIGHT_SUBTLE = RGBColor(0xF4, 0xF4, 0xF5)
C_LIGHT_LINE = RGBColor(0xE4, 0xE4, 0xE7)
C_LIGHT_INK = RGBColor(0x09, 0x09, 0x0B)
C_LIGHT_SEC = RGBColor(0x52, 0x52, 0x5B)
C_LIGHT_MUTED = RGBColor(0x71, 0x71, 0x7A)
C_LIGHT_ACCENT = RGBColor(0x0F, 0x76, 0x6E)
C_CRITICAL = RGBColor(0xC2, 0x3B, 0x2B)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def count_words(texts: list[str]) -> int:
    joined = " ".join(texts)
    tokens = re.findall(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9]+(?:[.,:/-][A-Za-zА-Яа-яЁё0-9]+)*", joined)
    return len(tokens)


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_line(slide, x: float, y: float, w: float, h: float, color: RGBColor) -> None:
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()


def add_rect(slide, x: float, y: float, w: float, h: float, fill: RGBColor, border: RGBColor | None = None, border_pt: float = 0.75) -> None:
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float = 14,
    bold: bool = False,
    color: RGBColor = C_LIGHT_INK,
    font: str = FONT_SANS,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_fitted_picture(slide, img_path: Path, x: float, y: float, w: float, h: float, border: RGBColor = C_LIGHT_LINE) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    box_ratio = w / h
    img_ratio = iw / ih
    if img_ratio > box_ratio:
        pw = w
        ph = w / img_ratio
    else:
        ph = h
        pw = h * img_ratio
    px = x + (w - pw) / 2
    py = y + (h - ph) / 2
    add_rect(slide, px - 0.02, py - 0.02, pw + 0.04, ph + 0.04, C_LIGHT_SURFACE, border=border, border_pt=1.0)
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))


def add_slide_chrome(slide, num: int, total: int, eyebrow: str, title: str, *, dark: bool = False) -> None:
    set_bg(slide, C_DARK_BG if dark else C_LIGHT_BG)
    accent = C_DARK_ACCENT if dark else C_LIGHT_ACCENT
    ink = C_DARK_INK if dark else C_LIGHT_INK
    muted = C_DARK_MUTED if dark else C_LIGHT_MUTED
    line = C_DARK_LINE if dark else C_LIGHT_LINE

    # Subtle 3px accent top bar on cover/closing only; crisp 1px top hairline on content
    if dark:
        add_line(slide, 0, 0, 13.333, 0.045, accent)
    else:
        add_line(slide, 0.65, 0.42, 0.35, 0.035, accent)

    if eyebrow:
        add_text(slide, eyebrow, 0.65, 0.52, 8.5, 0.3, size=10.5, bold=True, color=accent if not dark else C_DARK_ACCENT, font=FONT_MONO)
    if title:
        add_text(slide, title, 0.65, 0.84, 12.0, 0.95, size=27 if not dark else 34, bold=True, color=ink, font=FONT_SANS)
        if not dark:
            add_line(slide, 0.65, 1.82, 12.03, 0.015, line)

    # Footer hairline + slide index
    add_line(slide, 0.65, 6.95, 12.03, 0.012, line)
    add_text(slide, "LEAFGUARD AI  /  V8-GRAND", 0.65, 7.03, 5.0, 0.3, size=9.5, color=muted, font=FONT_MONO)
    add_text(slide, f"{num:02d} / {total:02d}", 10.68, 7.03, 2.0, 0.3, size=9.5, color=muted, font=FONT_MONO, align=PP_ALIGN.RIGHT)


def style_cell(cell, text: str, *, size: float = 12, bold: bool = False, color: RGBColor = C_LIGHT_INK, fill: RGBColor = C_LIGHT_SURFACE, font: str = FONT_SANS, align: PP_ALIGN = PP_ALIGN.LEFT) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.12)
    cell.margin_right = Inches(0.12)
    cell.margin_top = Inches(0.08)
    cell.margin_bottom = Inches(0.08)
    p = cell.text_frame.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def build_pptx() -> list[tuple[int, int, str]]:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    total = 9
    word_audit: list[tuple[int, int, str]] = []

    def track(idx: int, label: str, items: list[str]) -> None:
        wc = count_words(items)
        word_audit.append((idx, wc, label))
        if wc > 45:
            raise ValueError(f"Slide {idx} ({label}) exceeded 45 words: {wc} words")

    # ── SLIDE 1: COVER (#09090B) ────────────────────────────────────────────────
    s1 = prs.slides.add_slide(blank)
    add_slide_chrome(s1, 1, total, "", "", dark=True)
    add_text(s1, "AI HACKATHON · ОБЛАСТЬ АБАЙ · СЕМЕЙ", 0.65, 1.15, 9.0, 0.35, size=11, bold=True, color=C_DARK_ACCENT, font=FONT_MONO)
    add_text(s1, "LeafGuard AI", 0.65, 1.75, 11.5, 1.1, size=56, bold=True, color=C_DARK_INK)
    add_text(s1, "Локальный прогноз отказов оборудования на 7 дней с проверкой фактов на RU и KZ.", 0.65, 2.95, 10.6, 0.9, size=22, color=C_DARK_MUTED)
    add_line(s1, 0.65, 4.45, 12.03, 0.015, C_DARK_LINE)
    cover_stats = [
        ("0.87452", "Risk AP (4 фолда)"),
        ("0.99185", "Fault macro-F1 · 6/844 ошибок"),
        ("63 мс", "Карточка · 100% локально"),
    ]
    for i, (val, lbl) in enumerate(cover_stats):
        x = 0.65 + i * 4.1
        if i > 0:
            add_line(s1, x - 0.25, 4.78, 0.015, 1.25, C_DARK_LINE)
        add_text(s1, val, x, 4.82, 3.6, 0.65, size=34, bold=True, color=C_DARK_ACCENT if i == 0 else C_DARK_INK, font=FONT_MONO)
        add_text(s1, lbl, x, 5.56, 3.6, 0.4, size=12.5, color=C_DARK_MUTED)
    track(1, "Cover", [
        "AI HACKATHON Область Абай Семей",
        "LeafGuard AI",
        "Локальный прогноз отказов оборудования на 7 дней с проверкой фактов на RU и KZ",
        *[f"{v} {l}" for v, l in cover_stats],
    ])

    # ── SLIDE 2: PROBLEM (#FAFAFA) ──────────────────────────────────────────────
    s2 = prs.slides.add_slide(blank)
    h2 = "240 агрегатов без прогноза: до 7 дней скрытой деградации"
    add_slide_chrome(s2, 2, total, "01 / ПРОБЛЕМА", h2)
    add_rect(s2, 0.65, 2.18, 4.15, 4.35, C_LIGHT_SURFACE, border=C_LIGHT_LINE)
    add_line(s2, 0.65, 2.18, 4.15, 0.04, C_CRITICAL)
    add_text(s2, "0 ч", 0.95, 2.55, 3.5, 0.95, size=54, bold=True, color=C_CRITICAL, font=FONT_MONO)
    add_text(s2, "Запас после стопа", 0.95, 3.65, 3.55, 0.55, size=14.5, bold=True, color=C_LIGHT_INK)
    add_line(s2, 0.95, 4.45, 3.55, 0.015, C_LIGHT_LINE)
    add_text(s2, "0.565 F1", 0.95, 4.72, 3.5, 0.52, size=28, bold=True, color=C_LIGHT_INK, font=FONT_MONO)
    add_text(s2, "Базовый порог", 0.95, 5.34, 3.55, 0.7, size=13, color=C_LIGHT_SEC)

    tbl_shp = s2.shapes.add_table(4, 3, Inches(5.15), Inches(2.18), Inches(7.53), Inches(4.35))
    tbl = tbl_shp.table
    tbl.columns[0].width = Inches(1.85)
    tbl.columns[1].width = Inches(2.78)
    tbl.columns[2].width = Inches(2.90)
    rows2 = [
        ("Этап", "Пороги", "LeafGuard"),
        ("Окно", "После стопа", "За 3–7 дней"),
        ("Режим", "Ложные тревоги", "Норма режима"),
        ("Выезд", "Поиск вручную", "Топ-10 и наряд"),
    ]
    for r_i, row in enumerate(rows2):
        for c_i, val in enumerate(row):
            is_head = r_i == 0
            style_cell(
                tbl.cell(r_i, c_i),
                val,
                size=11 if is_head else 14,
                bold=is_head or c_i == 0 or c_i == 2,
                color=C_LIGHT_MUTED if is_head else (C_LIGHT_ACCENT if c_i == 2 else (C_LIGHT_INK if c_i == 0 else C_LIGHT_SEC)),
                fill=C_LIGHT_SUBTLE if is_head else C_LIGHT_SURFACE,
                font=FONT_MONO if is_head else FONT_SANS,
            )
    track(2, "Problem", [h2, "0 ч Запас после стопа", "0.565 F1 Базовый порог", *[c for r in rows2 for c in r]])

    # ── SLIDE 3: SOLUTION (#FAFAFA) ─────────────────────────────────────────────
    s3 = prs.slides.add_slide(blank)
    h3 = "LeafGuard: прогноз на 7 дней, 7 классов и наряд за 63 мс"
    add_slide_chrome(s3, 3, total, "02 / РЕШЕНИЕ", h3)
    pillars = [
        ("01", "Персональная норма", "Ожидаемый сигнал по нагрузке и погоде."),
        ("02", "99.2% точность", "7 классов дефектов: 6 ошибок из 844."),
        ("03", "Без облака", "ML и Qwen2.5-3B на одном ПК."),
    ]
    for idx, (num, head, desc) in enumerate(pillars):
        y = 2.15 + idx * 1.48
        add_line(s3, 0.65, y, 4.55, 0.015, C_LIGHT_LINE)
        add_text(s3, num, 0.65, y + 0.16, 0.55, 0.35, size=12, bold=True, color=C_LIGHT_ACCENT, font=FONT_MONO)
        add_text(s3, head, 1.25, y + 0.14, 3.95, 0.38, size=15.5, bold=True, color=C_LIGHT_INK)
        add_text(s3, desc, 1.25, y + 0.56, 3.95, 0.65, size=12.5, color=C_LIGHT_SEC)
    add_fitted_picture(s3, SHOTS / "02_dashboard_dossier_light.png", 5.55, 2.12, 7.13, 4.55)
    track(3, "Solution", [h3, *[f"{n} {h} {d}" for n, h, d in pillars]])

    # ── SLIDE 4: ARCHITECTURE (#FAFAFA) ─────────────────────────────────────────
    s4 = prs.slides.add_slide(blank)
    h4 = "893 признака, 4 фолда без утечки и 0 внешних API"
    add_slide_chrome(s4, 4, total, "03 / АРХИТЕКТУРА", h4)
    stages = [
        ("01", "Телеметрия", "26 датчиков"),
        ("02", "ML V8", "893 фичи · GBDT"),
        ("03", "SHAP", "Топ-факторы"),
        ("04", "Qwen2.5-3B", "1.8 ГБ GGUF"),
        ("05", "Guardrail", "Сверка чисел"),
    ]
    box_w = 2.16
    gap = 0.30
    for i, (num, name, desc) in enumerate(stages):
        x = 0.65 + i * (box_w + gap)
        is_last = i == len(stages) - 1
        add_rect(s4, x, 2.38, box_w, 2.75, C_LIGHT_SURFACE, border=C_LIGHT_ACCENT if is_last else C_LIGHT_LINE, border_pt=1.5 if is_last else 0.9)
        add_line(s4, x, 2.38, box_w, 0.045, C_LIGHT_ACCENT if is_last else C_LIGHT_INK)
        add_text(s4, num, x + 0.16, 2.58, 0.6, 0.3, size=11, bold=True, color=C_LIGHT_ACCENT, font=FONT_MONO)
        add_text(s4, name, x + 0.16, 2.94, box_w - 0.32, 0.42, size=15.5, bold=True, color=C_LIGHT_INK)
        add_text(s4, desc, x + 0.16, 3.48, box_w - 0.32, 1.45, size=12.5, color=C_LIGHT_SEC)
        if i < len(stages) - 1:
            add_text(s4, "->", x + box_w + 0.03, 3.48, 0.24, 0.4, size=13, bold=True, color=C_LIGHT_MUTED, font=FONT_MONO, align=PP_ALIGN.CENTER)

    add_rect(s4, 0.65, 5.55, 12.03, 0.95, C_LIGHT_SUBTLE, border=C_LIGHT_LINE)
    gov = [
        ("4 фолда", "Embargo 7 дн."),
        ("20% unseen", "Новые узлы"),
        ("242 pytest", "0 утечек"),
    ]
    for i, (k, v) in enumerate(gov):
        gx = 0.95 + i * 3.95
        add_text(s4, k, gx, 5.72, 3.5, 0.32, size=13.5, bold=True, color=C_LIGHT_INK, font=FONT_MONO)
        add_text(s4, v, gx, 6.06, 3.5, 0.3, size=12, color=C_LIGHT_SEC)
    track(4, "Architecture", [h4, *[f"{n} {t} {d}" for n, t, d in stages], *[f"{k} {v}" for k, v in gov]])

    # ── SLIDE 5: MAIN DASHBOARD SCREENSHOT (#FAFAFA) ────────────────────────────
    s5 = prs.slides.add_slide(blank)
    h5 = "Мастер за 10 секунд видит 240 агрегатов, 5 цехов и Топ-10 рисков"
    add_slide_chrome(s5, 5, total, "04 / ГЛАВНЫЙ ЭКРАН", h5)
    add_fitted_picture(s5, SHOTS / "01_dashboard_overview_light.png", 0.65, 2.02, 8.85, 4.72)
    notes5 = [
        ("01 · Матрица цехов", "Фильтр 5 цехов в 1 клик."),
        ("02 · Топ-10 рисков", "Поиск / и навигация стрелками."),
        ("03 · Досье за 63 мс", "Датчики, норма и наряд ТОиР."),
    ]
    for i, (t5, d5) in enumerate(notes5):
        y = 2.15 + i * 1.52
        add_line(s5, 9.8, y, 2.88, 0.015, C_LIGHT_LINE)
        add_text(s5, t5, 9.8, y + 0.15, 2.88, 0.38, size=13.5, bold=True, color=C_LIGHT_INK)
        add_text(s5, d5, 9.8, y + 0.56, 2.88, 0.8, size=12, color=C_LIGHT_SEC)
    track(5, "Main Dashboard", [h5, *[f"{a} {b}" for a, b in notes5]])

    # ── SLIDE 6: BILINGUAL KZ/RU SCREENSHOT (#FAFAFA) ───────────────────────────
    s6 = prs.slides.add_slide(blank)
    h6 = "Полный интерфейс, чек-лист и наряд ТОиР на казахском и русском"
    add_slide_chrome(s6, 6, total, "05 / ДВУЯЗЫЧНЫЙ КОНТУР RU · KZ", h6)
    add_fitted_picture(s6, SHOTS / "03_dashboard_kz_dark.png", 0.65, 2.02, 8.85, 4.72)
    notes6 = [
        ("40 / 40", "Языковых проверок RU и KZ."),
        ("1 клик", "Смена языка без сброса фильтров."),
        ("PDF-наряд", "Задание бригаде на языке смены."),
    ]
    for i, (t6, d6) in enumerate(notes6):
        y = 2.15 + i * 1.52
        add_line(s6, 9.8, y, 2.88, 0.015, C_LIGHT_LINE)
        add_text(s6, t6, 9.8, y + 0.14, 2.88, 0.45, size=22, bold=True, color=C_LIGHT_ACCENT if i == 0 else C_LIGHT_INK, font=FONT_MONO)
        add_text(s6, d6, 9.8, y + 0.64, 2.88, 0.72, size=12, color=C_LIGHT_SEC)
    track(6, "Bilingual RU/KZ", [h6, *[f"{a} {b}" for a, b in notes6]])

    # ── SLIDE 7: NUMERIC GUARDRAIL ON A0176 (#FAFAFA) ───────────────────────────
    s7 = prs.slides.add_slide(blank)
    h7 = "Guardrail на A0176: 30/30 проверок, 0 галлюцинаций"
    add_slide_chrome(s7, 7, total, "06 / ЗАЩИТА ОТ ГАЛЛЮЦИНАЦИЙ · A0176", h7)
    add_text(s7, "A0176 · РЕДУКТОР · 98.3%", 0.65, 2.04, 6.2, 0.3, size=10.5, bold=True, color=C_LIGHT_MUTED, font=FONT_MONO)
    t7_shp = s7.shapes.add_table(4, 4, Inches(0.65), Inches(2.40), Inches(6.25), Inches(2.9))
    t7 = t7_shp.table
    t7.columns[0].width = Inches(2.25)
    t7.columns[1].width = Inches(1.30)
    t7.columns[2].width = Inches(1.30)
    t7.columns[3].width = Inches(1.40)
    rows7 = [
        ("Датчик", "Факт", "Норма", "Откл."),
        ("2X", "3.40", "0.23", "+1398.8%"),
        ("Вибрация", "3.43", "0.47", "+636.8%"),
        ("Муфта", "79.38", "56.92", "+39.4%"),
    ]
    for r_i, row in enumerate(rows7):
        for c_i, val in enumerate(row):
            is_head = r_i == 0
            style_cell(
                t7.cell(r_i, c_i),
                val,
                size=10.5 if is_head else 12,
                bold=is_head or c_i in (1, 3),
                color=C_LIGHT_MUTED if is_head else (C_CRITICAL if c_i == 3 else C_LIGHT_INK),
                fill=C_LIGHT_SUBTLE if is_head else C_LIGHT_SURFACE,
                font=FONT_MONO if (is_head or c_i > 0) else FONT_SANS,
                align=PP_ALIGN.RIGHT if c_i > 0 else PP_ALIGN.LEFT,
            )
    add_rect(s7, 0.65, 5.55, 6.25, 1.0, C_LIGHT_SURFACE, border=C_LIGHT_LINE)
    add_text(s7, "Расцентровка валов (97.9%)", 0.85, 5.85, 5.85, 0.4, size=13.5, bold=True, color=C_LIGHT_INK)

    g_steps = [
        ("01", "Qwen2.5-3B читает JSON"),
        ("02", "guardrail.py сверяет числа"),
        ("03", "1 retry · 0 fallback"),
    ]
    for i, (st, sd) in enumerate(g_steps):
        y = 2.40 + i * 1.38
        add_rect(s7, 7.25, y, 5.43, 1.15, C_LIGHT_SURFACE, border=C_LIGHT_ACCENT if i == 2 else C_LIGHT_LINE, border_pt=1.25 if i == 2 else 0.75)
        add_text(s7, st, 7.48, y + 0.16, 4.95, 0.34, size=12, bold=True, color=C_LIGHT_ACCENT if i == 2 else C_LIGHT_INK, font=FONT_MONO)
        add_text(s7, sd, 7.48, y + 0.54, 4.95, 0.48, size=13, color=C_LIGHT_SEC)
    track(7, "Numeric Guardrail", [
        h7,
        "A0176 Редуктор 98.3% Расцентровка валов 97.9%",
        *[c for r in rows7 for c in r],
        *[f"{a} {b}" for a, b in g_steps],
    ])

    # ── SLIDE 8: METRICS & SPEED TABLE (#FAFAFA) ────────────────────────────────
    s8 = prs.slides.add_slide(blank)
    h8 = "0.87452 AP, 0.99185 F1 (6/844) и 63 мс на карточку"
    add_slide_chrome(s8, 8, total, "07 / МЕТРИКИ И ПРОИЗВОДИТЕЛЬНОСТЬ", h8)
    t8_shp = s8.shapes.add_table(5, 5, Inches(0.65), Inches(2.12), Inches(6.65), Inches(3.25))
    t8 = t8_shp.table
    widths8 = [1.85, 1.15, 1.25, 1.30, 1.10]
    for ci, cw in enumerate(widths8):
        t8.columns[ci].width = Inches(cw)
    rows8 = [
        ("Модель", "AP", "Unseen", "F1", "Ош."),
        ("Baseline", "0.71626", "—", "0.56487", "—"),
        ("V6", "0.87372", "0.85961", "0.98123", "14"),
        ("V7", "0.87372", "0.85961", "0.98780", "9"),
        ("V8-GRAND", "0.87452", "0.86168", "0.99185", "6"),
    ]
    for r_i, row in enumerate(rows8):
        is_head = r_i == 0
        is_best = r_i == 4
        for c_i, val in enumerate(row):
            style_cell(
                t8.cell(r_i, c_i),
                val,
                size=10.5 if is_head else 12,
                bold=is_head or is_best or c_i == 0,
                color=C_LIGHT_MUTED if is_head else (C_LIGHT_ACCENT if is_best else C_LIGHT_INK),
                fill=C_LIGHT_SUBTLE if (is_head or is_best) else C_LIGHT_SURFACE,
                font=FONT_MONO if (is_head or c_i > 0) else FONT_SANS,
                align=PP_ALIGN.RIGHT if c_i > 0 else PP_ALIGN.LEFT,
            )

    lat_items = [
        ("63 мс", "UI"),
        ("6.9 с", "LLM"),
        ("0.747", "AI4I"),
        ("1.000", "IMS"),
    ]
    for i, (lv, ll) in enumerate(lat_items):
        lx = 0.65 + i * 1.68
        add_rect(s8, lx, 5.62, 1.56, 1.0, C_LIGHT_SURFACE, border=C_LIGHT_LINE)
        add_text(s8, lv, lx + 0.12, 5.75, 1.32, 0.42, size=18, bold=True, color=C_LIGHT_INK, font=FONT_MONO)
        add_text(s8, ll, lx + 0.12, 6.20, 1.32, 0.32, size=10.5, color=C_LIGHT_SEC)

    add_fitted_picture(s8, CHARTS / "ml_progression.png", 7.55, 2.12, 5.13, 4.50)
    track(8, "Metrics & Speed", [h8, *[c for r in rows8 for c in r], *[f"{a} {b}" for a, b in lat_items]])

    # ── SLIDE 9: ROLLOUT & ROI CLOSING (#09090B) ────────────────────────────────
    s9 = prs.slides.add_slide(blank)
    h9 = "Пилот за 14 дней: окупаемость с 1 предотвращённого аварийного останова"
    add_slide_chrome(s9, 9, total, "08 / ВНЕДРЕНИЕ И ЭФФЕКТ", h9, dark=True)
    rollout = [
        ("ДНИ 1–5", "SCADA / CSV", "Локальный сервер цеха без интернета."),
        ("ДНИ 6–14", "Калибровка", "Пороги тревог под журнал ремонтов."),
        ("ЭФФЕКТ", "Плановый ТОиР", "Меньше простоев и точечный выезд."),
    ]
    for i, (phase, head, desc) in enumerate(rollout):
        x = 0.65 + i * 4.1
        if i > 0:
            add_line(s9, x - 0.22, 2.35, 0.015, 2.85, C_DARK_LINE)
        add_text(s9, phase, x, 2.40, 3.6, 0.32, size=11, bold=True, color=C_DARK_ACCENT, font=FONT_MONO)
        add_text(s9, head, x, 2.84, 3.6, 0.62, size=18, bold=True, color=C_DARK_INK)
        add_text(s9, desc, x, 3.62, 3.6, 1.35, size=13.5, color=C_DARK_MUTED)

    add_line(s9, 0.65, 5.65, 12.03, 0.015, C_DARK_LINE)
    add_text(s9, "github.com/Alem-AI-Hackathon/hack-f38b0b5a-leaf", 0.65, 5.95, 8.2, 0.4, size=14, bold=True, color=C_DARK_ACCENT, font=FONT_MONO)
    add_text(s9, "LeafGuard AI · V8-GRAND", 9.0, 5.95, 3.68, 0.4, size=13, color=C_DARK_MUTED, align=PP_ALIGN.RIGHT)
    track(9, "Closing & ROI", [h9, *[f"{a} {b} {c}" for a, b, c in rollout]])

    out_pptx = DOCS / "LeafGuard_Executive_Deck.pptx"
    prs.save(str(out_pptx))
    return word_audit


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html_deck() -> Path:
    """Build a crisp, standalone, print-ready HTML duplicate of the exact 9-slide Executive Deck."""
    shot_overview = img_data_uri(SHOTS / "01_dashboard_overview_light.png")
    shot_dossier = img_data_uri(SHOTS / "02_dashboard_dossier_light.png")
    shot_kz = img_data_uri(SHOTS / "03_dashboard_kz_dark.png")
    chart_prog = img_data_uri(CHARTS / "ml_progression.png")

    doc = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>LeafGuard AI — Executive Deck (V8-GRAND)</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap" />
<style>
  :root {{
    --sans: "Manrope", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --mono: "JetBrains Mono", "Cascadia Mono", Consolas, monospace;
    --dark-bg: #09090B;
    --dark-line: #27272A;
    --dark-ink: #FAFAFA;
    --dark-muted: #A1A1AA;
    --dark-accent: #14B8A6;
    --light-bg: #FAFAFA;
    --light-surf: #FFFFFF;
    --light-sub: #F4F4F5;
    --light-line: #E4E4E7;
    --light-ink: #09090B;
    --light-sec: #52525B;
    --light-muted: #71717A;
    --light-accent: #0F766E;
    --critical: #C23B2B;
    --ease: cubic-bezier(0.16, 1, 0.3, 1);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; background: #18181B; font-family: var(--sans); overflow: hidden; }}
  .deck {{ width: 100vw; height: 100vh; display: grid; place-items: center; }}
  .slide {{
    display: none;
    width: min(100vw, 177.78vh);
    height: min(100vh, 56.25vw);
    padding: 4.5% 4.9% 3.5%;
    position: relative;
    flex-direction: column;
    justify-content: space-between;
    background: var(--light-bg);
    color: var(--light-ink);
    border: 1px solid var(--light-line);
    animation: fadeIn 180ms var(--ease) both;
  }}
  .slide.active {{ display: flex; }}
  .slide.dark {{ background: var(--dark-bg); color: var(--dark-ink); border-color: var(--dark-line); border-top: 4px solid var(--dark-accent); }}
  .mono {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  .eyebrow {{ font: 700 12px/1 var(--mono); letter-spacing: 0.08em; text-transform: uppercase; color: var(--light-accent); margin-bottom: 10px; }}
  .slide.dark .eyebrow {{ color: var(--dark-accent); }}
  h1 {{ font-size: clamp(24px, 2.35vw, 36px); font-weight: 800; letter-spacing: -0.028em; line-height: 1.15; }}
  .cover-title {{ font-size: clamp(42px, 5vw, 72px); font-weight: 800; letter-spacing: -0.035em; line-height: 1.05; margin-top: 10px; }}
  .cover-sub {{ font-size: clamp(16px, 1.7vw, 24px); color: var(--dark-muted); max-width: 52ch; margin-top: 16px; line-height: 1.4; }}
  .head-rule {{ border-bottom: 1px solid var(--light-line); padding-bottom: 16px; }}
  .body {{ flex: 1; display: flex; flex-direction: column; justify-content: center; padding-block: 18px; min-height: 0; }}
  .footer {{ display: flex; justify-content: space-between; align-items: center; padding-top: 12px; border-top: 1px solid var(--light-line); font: 500 11px/1 var(--mono); color: var(--light-muted); }}
  .slide.dark .footer {{ border-color: var(--dark-line); color: var(--dark-muted); }}
  .grid-2-asym {{ display: grid; grid-template-columns: 0.85fr 1.35fr; gap: 28px; align-items: center; height: 100%; }}
  .grid-shot {{ display: grid; grid-template-columns: 1.55fr 0.65fr; gap: 24px; align-items: center; height: 100%; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.12fr 0.88fr; gap: 26px; align-items: center; height: 100%; }}
  .grid-3-dark {{ display: grid; grid-template-columns: repeat(3, 1fr); border-top: 1px solid var(--dark-line); padding-top: 26px; gap: 28px; }}
  .grid-3-dark > div + div {{ border-left: 1px solid var(--dark-line); padding-left: 24px; }}
  .stat-val {{ font: 700 clamp(28px, 3vw, 44px)/1.05 var(--mono); letter-spacing: -0.03em; }}
  .accent {{ color: var(--light-accent); }}
  .slide.dark .accent {{ color: var(--dark-accent); }}
  .crit {{ color: var(--critical); }}
  .muted {{ color: var(--light-sec); font-size: clamp(12px, 1.05vw, 15px); line-height: 1.45; }}
  .slide.dark .muted {{ color: var(--dark-muted); }}
  .card-hero {{ background: var(--light-surf); border: 1px solid var(--light-line); border-top: 3px solid var(--critical); padding: 24px; display: grid; gap: 12px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--light-surf); border: 1px solid var(--light-line); font-size: clamp(11.5px, 1vw, 14px); }}
  th, td {{ padding: 11px 13px; border-bottom: 1px solid var(--light-line); text-align: left; }}
  th {{ background: var(--light-sub); font: 600 11px/1 var(--mono); text-transform: uppercase; letter-spacing: 0.05em; color: var(--light-muted); }}
  td.num, th.num {{ text-align: right; font-family: var(--mono); }}
  tr.best td {{ background: var(--light-sub); font-weight: 700; color: var(--light-accent); }}
  .ledger-row {{ border-top: 1px solid var(--light-line); padding: 14px 0; display: grid; grid-template-columns: 36px 1fr; gap: 10px; }}
  .ledger-row h3 {{ font-size: clamp(14px, 1.25vw, 17px); font-weight: 700; margin-bottom: 4px; }}
  .shot-frame {{ background: var(--light-surf); border: 1px solid var(--light-line); padding: 6px; display: flex; align-items: center; justify-content: center; max-height: 100%; overflow: hidden; }}
  .shot-frame img {{ width: 100%; height: auto; max-height: 58vh; object-fit: contain; display: block; }}
  .flow {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; }}
  .stage {{ background: var(--light-surf); border: 1px solid var(--light-line); border-top: 3px solid var(--light-ink); padding: 16px; display: grid; gap: 8px; align-content: start; }}
  .stage.final {{ border-color: var(--light-accent); border-top-color: var(--light-accent); }}
  .stage h3 {{ font-size: 16px; font-weight: 700; }}
  .gov-strip {{ margin-top: 18px; display: grid; grid-template-columns: repeat(3, 1fr); background: var(--light-sub); border: 1px solid var(--light-line); padding: 12px 16px; gap: 12px; }}
  .guard-box {{ background: var(--light-surf); border: 1px solid var(--light-line); padding: 14px 16px; display: grid; gap: 5px; }}
  .guard-box.final {{ border-color: var(--light-accent); }}
  .speed-row {{ margin-top: 14px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .speed-cell {{ background: var(--light-surf); border: 1px solid var(--light-line); padding: 10px 12px; }}
  .nav-hud {{ position: fixed; right: 16px; bottom: 14px; display: flex; gap: 6px; z-index: 20; }}
  .nav-hud button {{ border: 1px solid #3f3f46; background: #18181b; color: #fafafa; font: 600 11px/1 var(--mono); padding: 6px 10px; border-radius: 4px; cursor: pointer; }}
  @keyframes fadeIn {{ from {{ opacity: 0.35; }} to {{ opacity: 1; }} }}
  @media print {{
    @page {{ size: 13.333in 7.5in; margin: 0; }}
    html, body {{ overflow: visible; background: #fff; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .deck {{ display: block; }}
    .slide {{ display: flex !important; width: 13.333in; height: 7.5in; page-break-after: always; break-after: page; border: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .shot-frame img {{ max-height: 4.55in; }}
    .nav-hud {{ display: none; }}
  }}
</style>
</head>
<body>
<main class="deck">
  <!-- 1. COVER -->
  <section class="slide dark active">
    <div style="margin-top:4%;">
      <div class="eyebrow">AI HACKATHON · ОБЛАСТЬ АБАЙ · СЕМЕЙ</div>
      <div class="cover-title">LeafGuard AI</div>
      <p class="cover-sub">Локальный прогноз отказов оборудования на 7 дней с проверкой фактов на RU и KZ.</p>
    </div>
    <div class="grid-3-dark">
      <div><div class="stat-val accent">0.87452</div><div class="muted" style="margin-top:6px;">Risk AP (4 фолда)</div></div>
      <div><div class="stat-val">0.99185</div><div class="muted" style="margin-top:6px;">Fault macro-F1 · 6/844 ошибок</div></div>
      <div><div class="stat-val">63 мс</div><div class="muted" style="margin-top:6px;">Карточка · 100% локально</div></div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>01 / 09</span></div>
  </section>

  <!-- 2. PROBLEM -->
  <section class="slide">
    <div class="head-rule">
      <div class="eyebrow">01 / ПРОБЛЕМА</div>
      <h1>240 агрегатов без прогноза: до 7 дней скрытой деградации</h1>
    </div>
    <div class="body">
      <div class="grid-2-asym">
        <div class="card-hero">
          <div class="stat-val crit">0 ч</div>
          <div style="font-weight:700;font-size:15px;">Запас после стопа</div>
          <hr style="border:0;border-top:1px solid var(--light-line);" />
          <div class="mono" style="font-size:26px;font-weight:700;">0.565 F1</div>
          <div class="muted">Базовый порог</div>
        </div>
        <table>
          <thead><tr><th>Этап</th><th>Пороги</th><th>LeafGuard</th></tr></thead>
          <tbody>
            <tr><td><b>Окно</b></td><td class="muted">После стопа</td><td><b class="accent">За 3–7 дней</b></td></tr>
            <tr><td><b>Режим</b></td><td class="muted">Ложные тревоги</td><td><b class="accent">Норма режима</b></td></tr>
            <tr><td><b>Выезд</b></td><td class="muted">Поиск вручную</td><td><b class="accent">Топ-10 и наряд</b></td></tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>02 / 09</span></div>
  </section>

  <!-- 3. SOLUTION -->
  <section class="slide">
    <div class="head-rule">
      <div class="eyebrow">02 / РЕШЕНИЕ</div>
      <h1>LeafGuard: прогноз на 7 дней, 7 классов и наряд за 63 мс</h1>
    </div>
    <div class="body">
      <div class="grid-2-asym">
        <div>
          <div class="ledger-row"><span class="mono accent" style="font-weight:700;">01</span><div><h3>Персональная норма</h3><p class="muted">Ожидаемый сигнал по нагрузке и погоде.</p></div></div>
          <div class="ledger-row"><span class="mono accent" style="font-weight:700;">02</span><div><h3>99.2% точность</h3><p class="muted">7 классов дефектов: 6 ошибок из 844.</p></div></div>
          <div class="ledger-row"><span class="mono accent" style="font-weight:700;">03</span><div><h3>Без облака</h3><p class="muted">ML и Qwen2.5-3B на одном ПК.</p></div></div>
        </div>
        <div class="shot-frame"><img src="{shot_dossier}" alt="Досье агрегата A0176" /></div>
      </div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>03 / 09</span></div>
  </section>

  <!-- 4. ARCHITECTURE -->
  <section class="slide">
    <div class="head-rule">
      <div class="eyebrow">03 / АРХИТЕКТУРА</div>
      <h1>893 признака, 4 фолда без утечки и 0 внешних API</h1>
    </div>
    <div class="body">
      <div class="flow">
        <div class="stage"><span class="mono accent" style="font-size:11px;font-weight:700;">01</span><h3>Телеметрия</h3><p class="muted">26 датчиков</p></div>
        <div class="stage"><span class="mono accent" style="font-size:11px;font-weight:700;">02</span><h3>ML V8</h3><p class="muted">893 фичи · GBDT</p></div>
        <div class="stage"><span class="mono accent" style="font-size:11px;font-weight:700;">03</span><h3>SHAP</h3><p class="muted">Топ-факторы</p></div>
        <div class="stage"><span class="mono accent" style="font-size:11px;font-weight:700;">04</span><h3>Qwen2.5-3B</h3><p class="muted">1.8 ГБ GGUF</p></div>
        <div class="stage final"><span class="mono accent" style="font-size:11px;font-weight:700;">05</span><h3>Guardrail</h3><p class="muted">Сверка чисел</p></div>
      </div>
      <div class="gov-strip">
        <div><div class="mono" style="font-weight:700;">4 фолда</div><div class="muted">Embargo 7 дн.</div></div>
        <div><div class="mono" style="font-weight:700;">20% unseen</div><div class="muted">Новые узлы</div></div>
        <div><div class="mono" style="font-weight:700;">242 pytest</div><div class="muted">0 утечек</div></div>
      </div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>04 / 09</span></div>
  </section>

  <!-- 5. MAIN DASHBOARD -->
  <section class="slide">
    <div class="head-rule">
      <div class="eyebrow">04 / ГЛАВНЫЙ ЭКРАН</div>
      <h1>Мастер за 10 секунд видит 240 агрегатов, 5 цехов и Топ-10 рисков</h1>
    </div>
    <div class="body">
      <div class="grid-shot">
        <div class="shot-frame"><img src="{shot_overview}" alt="Главный экран LeafGuard" /></div>
        <div>
          <div class="ledger-row" style="grid-template-columns:1fr;"><div><h3>01 · Матрица цехов</h3><p class="muted">Фильтр 5 цехов в 1 клик.</p></div></div>
          <div class="ledger-row" style="grid-template-columns:1fr;"><div><h3>02 · Топ-10 рисков</h3><p class="muted">Поиск / и навигация стрелками.</p></div></div>
          <div class="ledger-row" style="grid-template-columns:1fr;"><div><h3>03 · Досье за 63 мс</h3><p class="muted">Датчики, норма и наряд ТОиР.</p></div></div>
        </div>
      </div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>05 / 09</span></div>
  </section>

  <!-- 6. BILINGUAL RU/KZ -->
  <section class="slide">
    <div class="head-rule">
      <div class="eyebrow">05 / ДВУЯЗЫЧНЫЙ КОНТУР RU · KZ</div>
      <h1>Полный интерфейс, чек-лист и наряд ТОиР на казахском и русском</h1>
    </div>
    <div class="body">
      <div class="grid-shot">
        <div class="shot-frame"><img src="{shot_kz}" alt="Казахский интерфейс LeafGuard" /></div>
        <div>
          <div class="ledger-row" style="grid-template-columns:1fr;"><div><div class="mono accent" style="font-size:24px;font-weight:700;">40 / 40</div><p class="muted">Языковых проверок RU и KZ.</p></div></div>
          <div class="ledger-row" style="grid-template-columns:1fr;"><div><div class="mono" style="font-size:24px;font-weight:700;">1 клик</div><p class="muted">Смена языка без сброса фильтров.</p></div></div>
          <div class="ledger-row" style="grid-template-columns:1fr;"><div><div class="mono" style="font-size:24px;font-weight:700;">PDF-наряд</div><p class="muted">Задание бригаде на языке смены.</p></div></div>
        </div>
      </div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>06 / 09</span></div>
  </section>

  <!-- 7. NUMERIC GUARDRAIL -->
  <section class="slide">
    <div class="head-rule">
      <div class="eyebrow">06 / ЗАЩИТА ОТ ГАЛЛЮЦИНАЦИЙ · A0176</div>
      <h1>Guardrail на A0176: 30/30 проверок, 0 галлюцинаций</h1>
    </div>
    <div class="body">
      <div class="grid-2">
        <div style="display:grid;gap:12px;">
          <div class="mono" style="font-size:11px;font-weight:700;color:var(--light-muted);">A0176 · РЕДУКТОР · 98.3%</div>
          <table>
            <thead><tr><th>Датчик</th><th class="num">Факт</th><th class="num">Норма</th><th class="num">Откл.</th></tr></thead>
            <tbody>
              <tr><td>2X</td><td class="num"><b>3.40</b></td><td class="num">0.23</td><td class="num crit"><b>+1398.8%</b></td></tr>
              <tr><td>Вибрация</td><td class="num"><b>3.43</b></td><td class="num">0.47</td><td class="num crit"><b>+636.8%</b></td></tr>
              <tr><td>Муфта</td><td class="num"><b>79.38</b></td><td class="num">56.92</td><td class="num crit"><b>+39.4%</b></td></tr>
            </tbody>
          </table>
          <div class="guard-box"><b>Расцентровка валов (97.9%)</b></div>
        </div>
        <div style="display:grid;gap:14px;">
          <div class="guard-box"><div class="mono" style="font-size:12px;font-weight:700;">01</div><p class="muted">Qwen2.5-3B читает JSON</p></div>
          <div class="guard-box"><div class="mono" style="font-size:12px;font-weight:700;">02</div><p class="muted">guardrail.py сверяет числа</p></div>
          <div class="guard-box final"><div class="mono accent" style="font-size:12px;font-weight:700;">03</div><p class="muted">1 retry · 0 fallback</p></div>
        </div>
      </div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>07 / 09</span></div>
  </section>

  <!-- 8. METRICS & SPEED -->
  <section class="slide">
    <div class="head-rule">
      <div class="eyebrow">07 / МЕТРИКИ И ПРОИЗВОДИТЕЛЬНОСТЬ</div>
      <h1>0.87452 AP, 0.99185 F1 (6/844) и 63 мс на карточку</h1>
    </div>
    <div class="body">
      <div class="grid-2">
        <div>
          <table>
            <thead><tr><th>Модель</th><th class="num">AP</th><th class="num">Unseen</th><th class="num">F1</th><th class="num">Ош.</th></tr></thead>
            <tbody>
              <tr><td>Baseline</td><td class="num">0.71626</td><td class="num">—</td><td class="num">0.56487</td><td class="num">—</td></tr>
              <tr><td>V6</td><td class="num">0.87372</td><td class="num">0.85961</td><td class="num">0.98123</td><td class="num">14</td></tr>
              <tr><td>V7</td><td class="num">0.87372</td><td class="num">0.85961</td><td class="num">0.98780</td><td class="num">9</td></tr>
              <tr class="best"><td>V8-GRAND</td><td class="num">0.87452</td><td class="num">0.86168</td><td class="num">0.99185</td><td class="num">6</td></tr>
            </tbody>
          </table>
          <div class="speed-row">
            <div class="speed-cell"><div class="mono" style="font-size:18px;font-weight:700;">63 мс</div><div class="muted" style="font-size:11px;">UI</div></div>
            <div class="speed-cell"><div class="mono" style="font-size:18px;font-weight:700;">6.9 с</div><div class="muted" style="font-size:11px;">LLM</div></div>
            <div class="speed-cell"><div class="mono" style="font-size:18px;font-weight:700;">0.747</div><div class="muted" style="font-size:11px;">AI4I</div></div>
            <div class="speed-cell"><div class="mono" style="font-size:18px;font-weight:700;">1.000</div><div class="muted" style="font-size:11px;">IMS</div></div>
          </div>
        </div>
        <div class="shot-frame"><img src="{chart_prog}" alt="Прогресс метрик V4-V8" /></div>
      </div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>08 / 09</span></div>
  </section>

  <!-- 9. CLOSING -->
  <section class="slide dark">
    <div style="border-bottom:1px solid var(--dark-line);padding-bottom:16px;">
      <div class="eyebrow">08 / ВНЕДРЕНИЕ И ЭФФЕКТ</div>
      <h1>Пилот за 14 дней: окупаемость с 1 предотвращённого аварийного останова</h1>
    </div>
    <div class="body">
      <div class="grid-3-dark" style="border-top:0;padding-top:0;">
        <div><div class="mono accent" style="font-size:11.5px;font-weight:700;">ДНИ 1–5</div><h3 style="font-size:19px;margin:10px 0 8px;">SCADA / CSV</h3><p class="muted">Локальный сервер цеха без интернета.</p></div>
        <div><div class="mono accent" style="font-size:11.5px;font-weight:700;">ДНИ 6–14</div><h3 style="font-size:19px;margin:10px 0 8px;">Калибровка</h3><p class="muted">Пороги тревог под журнал ремонтов.</p></div>
        <div><div class="mono accent" style="font-size:11.5px;font-weight:700;">ЭФФЕКТ</div><h3 style="font-size:19px;margin:10px 0 8px;">Плановый ТОиР</h3><p class="muted">Меньше простоев и точечный выезд.</p></div>
      </div>
      <div style="margin-top:36px;padding-top:20px;border-top:1px solid var(--dark-line);display:flex;justify-content:space-between;align-items:center;">
        <span class="mono accent" style="font-size:15px;font-weight:700;">github.com/Alem-AI-Hackathon/hack-f38b0b5a-leaf</span>
        <span class="muted">LeafGuard AI · V8-GRAND</span>
      </div>
    </div>
    <div class="footer"><span>LEAFGUARD AI / V8-GRAND</span><span>09 / 09</span></div>
  </section>
</main>
<div class="nav-hud">
  <button type="button" id="prevBtn">←</button>
  <button type="button" id="nextBtn">→</button>
</div>
<script>
  const slides = [...document.querySelectorAll('.slide')];
  let idx = 0;
  function show(n) {{
    idx = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach((s, i) => s.classList.toggle('active', i === idx));
  }}
  document.getElementById('prevBtn').onclick = () => show(idx - 1);
  document.getElementById('nextBtn').onclick = () => show(idx + 1);
  document.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === ' ') {{ e.preventDefault(); show(idx + 1); }}
    if (e.key === 'ArrowLeft') {{ e.preventDefault(); show(idx - 1); }}
  }});
</script>
</body>
</html>
"""
    out_html = DOCS / "LeafGuard_Executive_Deck.html"
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def main() -> None:
    audit = build_pptx()
    html_path = build_html_deck()
    print("=== WORD COUNT AUDIT (LIMIT <= 45 WORDS/SLIDE) ===")
    for idx, wc, label in audit:
        print(f"  Slide {idx:02d} ({label:18s}): {wc:2d} words [OK]")
    print("PPTX:", DOCS / "LeafGuard_Executive_Deck.pptx")
    print("HTML:", html_path)


if __name__ == "__main__":
    main()
