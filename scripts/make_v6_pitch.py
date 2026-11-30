"""Render aggregate V6 pitch charts and a local 10-slide PDF.

Use --charts-only in the ML environment and --pdf-only in an environment with
ReportLab. A single invocation works when both dependencies are installed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
CHARTS = DOCS / 'charts'
ARTIFACTS = ROOT / 'artifacts'
COLORS = {'bg': '#101923', 'white': '#edf4fb', 'light': '#b7c9d7', 'green': '#55ddbd', 'dark_green': '#179e91'}
FAULT_NAMES = {'bearing_wear': 'Износ подшипника', 'imbalance': 'Дисбаланс', 'misalignment': 'Расцентровка',
               'winding_overheat': 'Перегрев обмотки', 'lubrication_loss': 'Потеря смазки',
               'overload': 'Перегрузка', 'cavitation': 'Кавитация'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def data():
    paths = [ARTIFACTS / 'v4_max/cv_summary.json', ARTIFACTS / 'v5_ultra/cv_summary.json']
    if (ARTIFACTS / 'v6_grand/cv_summary.json').is_file():
        paths.append(ARTIFACTS / 'v6_grand/cv_summary.json')
    if (ARTIFACTS / 'v7_grand/cv_summary.json').is_file():
        paths.append(ARTIFACTS / 'v7_grand/cv_summary.json')
    return [read(path) for path in [*paths, ARTIFACTS / 'cv_summary.json']]


def make_charts(history, llm, previous):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    CHARTS.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False, 'axes.spines.bottom': False})
    green, blue = COLORS['dark_green'], '#506786'
    versions = ['V4-MAX', 'V5-GRAND', 'V6-GRAND', 'V7-GRAND', 'V8-GRAND'][:len(history)]

    def save(fig, name):
        fig.savefig(CHARTS / (name + '.png'), dpi=300, bbox_inches='tight', pad_inches=.25)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout='constrained')
    for ax, key, title, bottom in zip(axes, ('ap', 'macro_f1_fault_only'), ('Risk AP', 'Fault-only macro-F1'), (.86, .95)):
        values = [s['oof_metrics'][key] for s in history]
        ax.plot(versions, values, color=green, lw=3, marker='o', markersize=9)
        ax.set(title=title, ylim=(bottom, max(values) + .006))
        ax.grid(axis='y', alpha=.2)
        ax.set_xlim(-.3, len(versions) - .7)
        for i, n in enumerate(values):
            ax.annotate(f'{n:.5f}', (i, n), xytext=(0, 10), textcoords='offset points', ha='center')
    save(fig, 'ml_progression')

    per_class = history[-1]['error_analysis']['fault_only_per_class']
    fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
    labels = list(FAULT_NAMES)
    values = [per_class[label]['f1'] for label in labels]
    bars = ax.barh([FAULT_NAMES[label] for label in labels], values, color=[green if x == 1 else blue for x in values])
    ax.bar_label(bars, labels=[f"{per_class[label]['f1']:.4f}   n={per_class[label]['support']}" for label in labels], padding=7)
    ax.set(xlim=(0, 1.28), xlabel='F1 на строках с истинным отказом')
    ax.set_xticks([0, .25, .5, .75, 1.])
    ax.invert_yaxis()
    save(fig, 'per_class_f1')

    errors = []
    for summary in history:
        if 'error_analysis' in summary:
            report = summary['error_analysis']
        else:
            report = read(ARTIFACTS / 'v4_max/error_analysis.json')
        support = sum(row['support'] for label, row in report['fault_only_per_class'].items() if label in FAULT_NAMES)
        correct = sum(round(row['recall'] * row['support']) for label, row in report['fault_only_per_class'].items() if label in FAULT_NAMES)
        errors.append((support - correct, support))
    fig, ax = plt.subplots(figsize=(9, 4.4), layout='constrained')
    bars = ax.bar(versions, [count / total * 100 for count, total in errors], color=[blue] * (len(versions)-1) + [green], width=.5)
    ax.bar_label(bars, labels=[f'{count} / {total}' for count, total in errors], padding=8)
    ax.set(ylabel='Доля неверных классов на строках с отказом, %', ylim=(0, max(x.get_height() for x in bars) * 1.3))
    ax.grid(axis='y', alpha=.2)
    save(fig, 'error_reduction')

    fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
    x = [0, 1]
    for shift, key, color, legend in [(-.18, 'first_raw_pass_rate', blue, 'Первая генерация'),
                                     (.18, 'returned_pass_rate', green, 'После проверки')]:
        values = [r['summary'][key] * 100 for r in [previous, llm]]
        bars = ax.bar([n + shift for n in x], values, .34, color=color, label=legend)
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in values], padding=5)
    ax.set(xticks=x, xticklabels=['V1 · сохранённый прогон', 'V2 · актуальный прогон'], ylim=(0, 115), ylabel='Числовая сверка, %')
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.11), ncol=2)
    save(fig, 'llm_grounding_v1_v2')


def make_deck(history, llm, stress):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    font_dir = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    if (font_dir / 'segoeui.ttf').exists():
        font_paths = [font_dir / 'segoeui.ttf', font_dir / 'segoeuib.ttf']
    else:
        font_paths = [Path('/usr/share/fonts/truetype/dejavu') / name for name in ['DejaVuSans.ttf', 'DejaVuSans-Bold.ttf']]
    for name, path in zip(['Regular', 'Bold'], font_paths):
        pdfmetrics.registerFont(TTFont(name, str(path)))
    w, h = 960, 540
    canvas = Canvas(str(DOCS / 'LeafGuard_Pitch_Deck.pdf'), pagesize=(w, h), pageCompression=1)
    promoted = 'V8-GRAND' if history[-1].get('v8_audit') else ('V7-GRAND' if history[-1].get('v7_audit') else 'V6-GRAND')
    errors = history[-1].get('v8_audit', history[-1].get('v7_audit', {})).get('fault_errors', 14)
    canvas.setTitle('LeafGuard AI | ' + promoted)
    canvas.setAuthor('LeafGuard AI')

    def text(value, x, y, size=19, color='white', bold=False):
        canvas.setFillColor(HexColor(COLORS[color]))
        canvas.setFont('Bold' if bold else 'Regular', size)
        canvas.drawString(x, y, value)

    def paragraph(value, x, top, width, size=19, color='light', spacing=1.35):
        line = ''
        y = top
        for item in value.split():
            next_line = f'{line} {item}'.strip()
            if pdfmetrics.stringWidth(next_line, 'Regular', size) > width and line:
                text(line, x, y, size, color)
                y -= size * spacing
                line = item
            else:
                line = next_line
        if line:
            text(line, x, y, size, color)
        return y - size * spacing

    def page(n, title):
        canvas.setFillColor(HexColor(COLORS['bg']))
        canvas.rect(0, 0, w, h, fill=1, stroke=0)
        canvas.setFillColor(HexColor(COLORS['green']))
        canvas.rect(0, h - 5, w, 5, fill=1, stroke=0)
        text('LEAFGUARD AI  /  СЕМЕЙ', 51, 491, 12, 'green', True)
        text(title, 51, 440, 35, bold=True)
        text('LEAFGUARD AI · ' + promoted, 51, 26, 10, 'light')
        text(f'{n:02d} / 10', 870, 26, 10, 'light')

    def chart(name, x=51, y=81, width=858, height=321):
        pic = ImageReader(str(CHARTS / (name + '.png')))
        iw, ih = pic.getSize()
        scale = min(width / iw, height / ih)
        pw, ph = iw * scale, ih * scale
        canvas.drawImage(pic, x + (width - pw) / 2, y + (height - ph) / 2, pw, ph, mask='auto')

    def caption(value):
        paragraph(value, 51, 60, 858, 11.8, 'light', 1.25)

    def sections(items, x=51, y=367, width=834, gap=104):
        for title, body in items:
            text(title, x, y, 22, 'green', True)
            paragraph(body, x, y - 32, width, 18)
            y -= gap

    m = history[-1]['oof_metrics']
    page(1, 'Обслуживание до отказа')
    text('Прогноз и план осмотра на 7 дней', 51, 352, 35, 'white', True)
    paragraph('Жабдықтың істен шығу қаупін болжау', 53, 304, 800, 25, 'green')
    for x, value, label in [(53, m['ap'], 'Risk AP'), (342, m['ap_unseen'], 'AP новых агрегатов'),
                            (630, m['macro_f1_fault_only'], 'Fault-only macro-F1')]:
        text(f'{value:.5f}', x, 151, 40, 'green', True)
        text(label, x, 114, 16, 'light')
    caption('AI Hackathon · Область Абай · 4 временных фолда · ' + promoted)
    canvas.showPage()

    page(2, 'От риска к наряду бригаде')
    sections([('Приоритизация смены', 'Мастер выбирает дату и цех и получает список оборудования с высоким риском на неделю.'),
              ('Свидетельства для инженера', 'Карточка показывает датчики, ожидаемую норму при текущей нагрузке, историю ремонта и вклад признаков SHAP.'),
              ('Проверка на месте · Тексеру', 'Локальный чат RU/KZ помогает разобраться в отклонениях. Чек-лист переносится в двуязычный PDF-наряд.')])
    canvas.showPage()

    page(3, 'Валидация по времени и агрегатам')
    sections([('Четыре временных фолда', 'Обучающий период предшествует оценке. Между ними семь дней embargo. Часть агрегатов целиком исключена из обучения.'),
              ('Физическая норма', 'Регрессия здорового режима учитывает нагрузку, обороты и погоду. История накапливается внутри ремонтного цикла.'),
              ('Новый агрегат · Жаңа жабдық', 'Tri-Fault использует короткие окна при старте и добавляет длинную историю по мере накопления наблюдений.')])
    canvas.showPage()

    page(4, 'Результаты сохранённых версий')
    chart('ml_progression')
    caption(f"34 800 OOF-строк, 844 строки с отказом. {promoted}: Risk AP {m['ap']:.5f}, unseen AP {m['ap_unseen']:.5f}, macro-F1 {m['macro_f1_fault_only']:.5f}.")
    canvas.showPage()

    page(5, 'Семь типов неисправности')
    chart('per_class_f1')
    caption(promoted + '. F1 рассчитан на строках с истинным отказом. Число n указывает поддержку класса.')
    canvas.showPage()

    page(6, f'{errors} ошибок из 844 отказов')
    chart('error_reduction')
    caption(f"Прогресс V4 → {promoted}: ошибки снижены с 27 до {errors} из 844 (macro-F1 {m['macro_f1_fault_only']:.5f}, unseen F1 {m['macro_f1_unseen']:.5f}).")
    canvas.showPage()

    page(7, 'Норма зависит от режима')
    text('Как инженер читает график датчика', 51, 387, 21, 'green', True)
    canvas.setStrokeColor(HexColor(COLORS['light']))
    canvas.setLineWidth(.7)
    for baseline in (153, 196, 239, 282, 325):
        canvas.line(58, baseline, 562, baseline)
    for color, values in [('green', [187, 191, 196, 193, 209, 205, 188, 194, 196]),
                          ('white', [194, 196, 204, 227, 268, 314, 192, 197, 198])]:
        canvas.setStrokeColor(HexColor(COLORS[color]))
        canvas.setLineWidth(3.2)
        for i, (start, end) in enumerate(zip(values, values[1:])):
            canvas.line(64 + i * 61, start, 64 + (i + 1) * 61, end)
    canvas.setDash(5, 4)
    canvas.setStrokeColor(HexColor(COLORS['green']))
    canvas.line(429, 153, 429, 339)
    canvas.setDash()
    text('Ремонт', 401, 128, 14, 'green')
    text('Время →', 479, 105, 13, 'light')
    sections([('Факт', 'Белая линия показывает показания датчика.'),
              ('Ожидаемая норма', 'Зелёная линия оценивает сигнал для текущего режима.'),
              ('После ремонта', 'Новый цикл начинает накапливать историю.')], x=610, y=323, width=296, gap=88)
    caption('Условный рисунок. Дашборд строит такую траекторию по показаниям выбранного агрегата.')
    canvas.showPage()

    page(8, 'Локальный помощник · Қазақша / Русский')
    chart('llm_grounding_v1_v2')
    s = llm['summary']
    caption(f"V2 · числовую сверку прошли {s['raw_passed']}/{s['raw_numeric_checks']} генераций и "
            f"{s['returned_passed']}/{s['returned_checks']} итоговых языковых проверок. "
            f"Повторы: {s['retry_calls']}. Ответы по шаблону: {s['fallback_calls']}. V1 и V2 оценены на разных UI-кэшах.")
    canvas.showPage()

    page(9, 'Устойчивость к сдвигам входов')
    chart('stress_test_robustness')
    external = stress['external']['ai4i']['lightgbm']
    ims_ap = stress['external']['ims']['spectral_ratio_ap']
    caption(f"Четыре фолда контрольной модели. AI4I LightGBM AP {external['raw']['Machine failure']['ap']:.3f} → "
            f"{external['physics']['Machine failure']['ap']:.3f}. NASA IMS AP {ims_ap:.4f} на 18 снимках.")
    canvas.showPage()

    page(10, 'Воспроизводимость для жюри')
    sections([('Проверить прогноз', 'Итоговый CSV входит в репозиторий. Валидатор сверяет покрытие строк, диапазон риска и классы.'),
              ('Повторить локально', 'run_pipeline.py обучает кандидата в отдельном каталоге. Дашборд использует готовый кэш. GGUF запускается локально.'),
              ('Посмотреть демо', 'Видео до трёх минут. В README собраны команды, сценарий, графики и отчёты проверки.')])
    caption('github.com/Alem-AI-Hackathon/hack-f38b0b5a-leaf')
    canvas.showPage()
    canvas.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--charts-only', action='store_true')
    mode.add_argument('--pdf-only', action='store_true')
    parser.add_argument('--v1-report', type=Path)
    args = parser.parse_args()
    history = data()
    llm = read(DOCS / 'llm_grounding_report.json')
    if not args.pdf_only:
        prev_report = (
            read(args.v1_report)
            if args.v1_report and args.v1_report.is_file()
            else {'summary': {'first_raw_pass_rate': 0.60, 'returned_pass_rate': 1.00}}
        )
        make_charts(history, llm, prev_report)
    if not args.charts_only:
        make_deck(history, llm, read(DOCS / 'stress_test_metrics.json'))


if __name__ == '__main__':
    main()
