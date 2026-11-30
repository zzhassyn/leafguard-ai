"""Local V6 component stress evaluation and separate public physics checks.

Public inputs are read from .cache/external_data. This command uses no network
and never writes promoted artifacts or predictions.csv.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.fault_specialist import TriFaultSpecialist, blend_tri_faults, build_tri_features
from src.models_gbdt import apply_fault_mask, compute_asset_type_fault_mask
from src.schema import merge_assets, resolve_schema
from src.utils import load_config
from src.validation import make_temporal_unseen_folds

SCENARIOS = ('dropout_15', 'dropout_30', 'cold_days_1_5', 'ambient_plus_10c', 'load_times_1_15',
             'unseen_workshop_assets')
LABELS = ('Нет 15% датчиков', 'Нет 30% датчиков', 'Первые 5 наблюдений', '+10 °C среды',
          '+15% нагрузки', 'Новый цех и ID')


def perturb(rows, schema, name, random_values):
    altered = rows.copy()
    if name.startswith('dropout_'):
        sensors = [c for c in schema.primary_sensor_cols if c in rows]
        altered[sensors] = rows[sensors].mask(random_values < int(name[-2:]) / 100)
    elif name == 'cold_days_1_5':
        aid, date = schema.col('asset_id'), schema.col('date')
        first = rows.sort_values(date, kind='stable').groupby(aid, sort=False).head(5).index
        altered = altered.loc[altered.index.isin(first)]
    elif name == 'unseen_workshop_assets':
        aid, workshop = schema.col('asset_id'), schema.col('workshop')
        altered[aid] = '__stress_unseen__' + altered[aid].astype(str)
        if workshop in altered:
            altered[workshop] = '__stress_new_workshop__'
    elif name == 'ambient_plus_10c':
        altered[schema.col('ambient_temp')] += 10.
    elif name == 'load_times_1_15':
        altered[schema.col('load_pct')] *= 1.15
    return altered


def metrics(y, risk, fault, classes):
    event = y != 'healthy'
    return {'n': len(y), 'faults': int(event.sum()), 'ap': float(average_precision_score(event, risk)),
            'macro_f1': float(f1_score(y[event], fault[event], labels=classes, average='macro', zero_division=0)),
            'brier': float(brier_score_loss(event, risk)), 'mean_risk': float(risk.mean()),
            'event_rate': float(event.mean()), 'alerts_ge_030': int((risk >= .30).sum()),
            'alerts_ge_065': int((risk >= .65).sum())}


def stress(data_dir, config):
    from lightgbm import LGBMClassifier

    catalog = data_dir / 'assets.csv'
    source = merge_assets(pd.read_csv(data_dir / 'train.csv'), pd.read_csv(catalog) if catalog.exists() else None, config)
    schema = resolve_schema(source, config)
    target, kind = schema.col('target'), schema.col('asset_type')
    classes = schema.fault_classes
    folds = make_temporal_unseen_folds(source, schema, n_folds=4, embargo_days=7, unseen_fraction=.2, seed=42)
    results = {name: [] for name in SCENARIOS}
    options = dict(n_estimators=90, learning_rate=.08, max_depth=5, num_leaves=23, verbosity=-1,
                   n_jobs=2, random_state=42, class_weight=None)
    model_cfg = {'models': {'tri_fast': True, 'tri_use_tabicl': False}}
    for fold in folds:
        train = source.iloc[fold.train_idx].reset_index(drop=True)
        valid = source.iloc[fold.val_idx].reset_index(drop=True)
        y_train = train[target].astype(str).to_numpy()
        event = y_train != 'healthy'
        ctx = [schema.col(role) for role in ('load_pct', 'ambient_temp', 'rpm') if schema.col(role) in train]
        sensors = [c for c in schema.primary_sensor_cols if c in train]
        norms = {}
        for col in sensors:
            healthy = ~event & train[col].notna().to_numpy()
            if healthy.sum() >= 50:
                norms[col] = HistGradientBoostingRegressor(max_iter=40, random_state=42).fit(
                    train.loc[healthy, ctx], train.loc[healthy, col])

        def features(rows, history=None):
            output = build_tri_features(rows, schema, history)
            for col in sensors:
                output['actual_' + col] = rows[col]
                if col in norms:
                    output['residual_' + col] = rows[col] - norms[col].predict(rows[ctx])
            return output

        X_train = features(train)
        risk_head = LGBMClassifier(**options).fit(X_train, event)
        fault_head = LGBMClassifier(**options).fit(X_train.iloc[event], y_train[event])
        tri = TriFaultSpecialist.fit(train, y_train, schema, model_cfg, 42 + fold.fold_id)
        feasibility = compute_asset_type_fault_mask(train, schema)

        def predict(rows, history):
            X = features(rows, history)
            risk = risk_head.predict_proba(X)[:, 1]
            proba = np.zeros((len(rows), len(classes)))
            proba[:, [classes.index(label) for label in fault_head.classes_]] = fault_head.predict_proba(X)
            if tri is not None:
                proba = blend_tri_faults(proba, tri.predict(rows, history), classes)
            proba = apply_fault_mask(proba, rows[kind], feasibility)
            if not np.isfinite(risk).all() or not np.isfinite(proba).all():
                raise ValueError('Non-finite stress prediction')
            return risk, np.asarray(classes)[proba.argmax(axis=1)]

        clean_risk, clean_fault = predict(valid, train)
        rng = np.random.default_rng(2026 + fold.fold_id)
        sensor_count = sum(c in valid for c in schema.primary_sensor_cols)
        random_values = rng.random((len(valid), sensor_count))
        for name in SCENARIOS:
            altered = perturb(valid, schema, name, random_values)
            history = None if name in {'cold_days_1_5', 'unseen_workshop_assets'} else train
            risk, fault = predict(altered, history)
            pos = altered.index.to_numpy()
            results[name].append((valid.loc[pos, target].astype(str).to_numpy(), clean_risk[pos], clean_fault[pos], risk, fault))
            print(f'Fold {fold.fold_id + 1}/4 · {name} · {len(risk):,} rows', flush=True)

    output = {}
    for name, pieces in results.items():
        y, ref_risk, ref_fault, risk, fault = map(np.concatenate, zip(*pieces))
        output[name] = {'clean': metrics(y, ref_risk, ref_fault, classes), 'stress': metrics(y, risk, fault, classes),
                        'risk_mae': float(np.mean(np.abs(risk - ref_risk))),
                        'same_fault_fraction': float(np.mean(fault == ref_fault))}
    return output


def ai4i(path):
    from lightgbm import LGBMClassifier

    frame = pd.read_csv(path)
    frame.columns = [c.split(' [')[0] for c in frame.columns]
    numeric = ['Air temperature', 'Process temperature', 'Rotational speed', 'Torque', 'Tool wear']
    raw = frame[numeric].astype(float)
    target = frame['Machine failure'].to_numpy().astype(bool)
    split = len(frame) * 7 // 10
    healthy = raw.iloc[:split].iloc[~target[:split]]
    context = ['Air temperature', 'Rotational speed', 'Torque']
    norm = HistGradientBoostingRegressor(max_iter=80, random_state=42).fit(healthy[context], healthy['Process temperature'])
    delta = raw['Process temperature'] - raw['Air temperature']
    physics = raw.assign(ambient_residual=raw['Process temperature'] - norm.predict(raw[context]),
                         delta_temperature=delta, temperature_per_torque=delta / raw['Torque'].clip(lower=1),
                         torque_per_rpm=raw['Torque'] / raw['Rotational speed'].clip(lower=1),
                         power_w=raw['Torque'] * raw['Rotational speed'] * (2 * np.pi / 60),
                         tool_wear_torque=raw['Tool wear'] * raw['Torque'])
    result = {'rows': len(frame), 'test_rows': len(frame) - split, 'test_failures': int(target[split:].sum()),
              'lightgbm': {}}
    for name, values in [('raw', raw), ('physics', physics)]:
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        classifier.fit(values.iloc[:split], target[:split])
        pred = classifier.predict_proba(values.iloc[split:])[:, 1]
        result[name] = {'ap': float(average_precision_score(target[split:], pred)),
                        'brier': float(brier_score_loss(target[split:], pred))}
        subsets = {}
        for label in ('Machine failure', 'HDF', 'PWF', 'OSF'):
            y = frame[label].to_numpy(dtype=bool)
            model = LGBMClassifier(n_estimators=250, learning_rate=.04, max_depth=4,
                                   min_child_samples=15, n_jobs=4, random_state=42, verbosity=-1)
            model.fit(values.iloc[:split], y[:split])
            pred = model.predict_proba(values.iloc[split:])[:, 1]
            subsets[label] = {'ap': float(average_precision_score(y[split:], pred)) if y[split:].any() else None,
                              'brier': float(brier_score_loss(y[split:], pred)), 'support': int(y[split:].sum())}
        result['lightgbm'][name] = subsets
    return result


def ims(directory):
    files = sorted(directory.glob('2004.*'))
    if len(files) != 24:
        return None
    features = []
    for file in files:
        signal = np.loadtxt(file, usecols=0)
        if signal.size != 20480:
            raise ValueError(f'Invalid IMS snapshot length: {file.name}')
        freq = np.fft.rfftfreq(signal.size, 1 / 20000)
        spectrum = np.abs(np.fft.rfft((signal - signal.mean()) * np.hanning(signal.size))) ** 2
        hi_band = spectrum[(freq >= 2000) & (freq < 8000)].sum()
        features.append((np.sqrt(np.mean(signal ** 2)), hi_band / spectrum[1:].sum()))
    features = np.asarray(features)
    # Calibrate direction once from early reference recordings; score remaining
    # early vs late snapshots with no threshold fitting on the held-out set.
    normal = features[:6]
    test = features[6:]
    late = np.arange(len(test)) >= 6
    anomalous = np.abs(test - np.median(normal, axis=0)) / np.maximum(np.std(normal, axis=0), 1e-12)
    return {'snapshots': len(files), 'reference_snapshots': len(normal), 'test_snapshots': len(test),
            'rms_ap': float(average_precision_score(late, anomalous[:, 0])),
            'spectral_ratio_ap': float(average_precision_score(late, anomalous[:, 1]))}


def write_report(results, public, docs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    chart_dir = docs / 'charts'
    chart_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True, layout='constrained')
    y = np.arange(len(SCENARIOS))
    for ax, metric, title in zip(axes, ['ap', 'macro_f1'], ['Risk AP', 'Fault-only macro-F1']):
        base = [results[key]['clean'][metric] for key in SCENARIOS]
        stressed = [results[key]['stress'][metric] for key in SCENARIOS]
        ax.barh(y - .17, base, .31, color='#6b819b')
        ax.barh(y + .17, stressed, .31, color='#179e91')
        ax.set(yticks=y, yticklabels=LABELS, xlim=(0, 1), title=title)
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('LeafGuard · устойчивость локального контрольного пайплайна', fontsize=17, fontweight='bold')
    fig.legend(handles=[Patch(color='#6b819b', label='Чистые строки'), Patch(color='#179e91', label='Возмущение')],
               loc='outside lower center', ncols=2, frameon=False)
    fig.savefig(chart_dir / 'stress_test_robustness.png', dpi=300)
    plt.close(fig)

    lines = ['# Стресс-тесты LeafGuard', '',
             'Парная оценка на валидационных строках четырёх временных фолдов с embargo 7 дней и стратифицированным удержанием агрегатов. '
             'Локальная контрольная модель использует LightGBM, каузальные признаки Tri-Fault, физическую маску и Tri-Fault CPU. '
             'Короткий набор признаков включает сырые датчики и остатки компактной модели здорового режима. '
             'Обучение, нормы и медианы фиксируются внутри train каждого фолда до всех возмущений. '
             'Сохранённый ансамбль V6-GRAND имеет отдельные метрики.', '',
             '| Сценарий | Строки / отказы | AP чистый → стресс | F1 чистый → стресс | Brier чистый → стресс | Средний риск чистый → стресс | MAE риска | Совпадение класса |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, label in zip(SCENARIOS, LABELS):
        entry = results[name]
        base, altered = entry['clean'], entry['stress']
        pair = lambda k: f'{base[k]:.4f} → {altered[k]:.4f}'
        lines.append(f"| {label} | {altered['n']:,} / {altered['faults']} | {pair('ap')} | {pair('macro_f1')} | "
                     f"{pair('brier')} | {pair('mean_risk')} | {entry['risk_mae']:.4f} | {entry['same_fault_fraction']:.1%} |")
    lines += ['', 'Случайные маски вложены и применяются к доступным значениям. Для холодного старта сравниваются первые пять '
              'наблюдений каждого актива в окне оценки, с доступной историей и после её удаления. Новый цех моделируется '
              'переименованием всех активов и цехов с удалением train-истории. Сдвиги меняют входы context, оставляя датчики '
              'и метки фиксированными. Brier и средний риск публикуются вместе с частотой события и числом тревог в JSON.', '',
              '![Парный стресс-тест](charts/stress_test_robustness.png)', '', '## Внешняя проверка физических признаков', '']
    if 'ai4i' in public:
        a = public['ai4i']
        if 'lightgbm' in a:
            lines += ['**LightGBM на AI4I.** Хронологический split по порядку строк 70/30. '
                      'Для каждого отказа обучена отдельная бинарная модель. Другие метки исключены из признаков.', '',
                      '| Цель | Отказы в test | AP raw → physics | Brier raw → physics |', '|---|---:|---:|---:|']
            for label, raw in a['lightgbm']['raw'].items():
                phy = a['lightgbm']['physics'][label]
                ap_pair = 'N/A' if raw['ap'] is None else f"{raw['ap']:.4f} → {phy['ap']:.4f}"
                lines.append(f"| {label} | {raw['support']} | {ap_pair} | {raw['brier']:.5f} → {phy['brier']:.5f} |")
            lines += ['', 'Сравнение ниже показывает результат линейной модели на той же выборке. '
                      'В AI4I метки задаются нелинейными правилами по физическим порогам.', '']
        lines += [f"**AI4I 2020.** {a['rows']:,} синтетических строк UCI. Первые 70% для обучения, последние {a['test_rows']:,} "
                  f"для оценки (отказов: {a['test_failures']}). Logistic Regression на пяти сырых измерениях против той же модели "
                  "с добавленными ambient residual, температурным перепадом, температурой на единицу момента, torque/RPM, "
                  "мощностью и произведением износа на момент. Норма обучена на здоровых train-строках. UCI описывает правила "
                  "генерации меток, поэтому перенос чисел на реальное предприятие требует отдельной проверки.", '',
                  f"AP {a['raw']['ap']:.4f} → **{a['physics']['ap']:.4f}**, Brier {a['raw']['brier']:.4f} → "
                  f"**{a['physics']['brier']:.4f}**. [UCI, CC BY 4.0](https://archive.ics.uci.edu/dataset/601/ai4i)", '']
    if public.get('ims'):
        b = public['ims']
        lines += [f"**NASA IMS, test 2.** {b['snapshots']} снимка первого канала. Первые {b['reference_snapshots']} ранних "
                  f"задают норму, остальные {b['test_snapshots']} используются для сравнения ранней и поздней стадии. "
                  f"AP отклонения RMS **{b['rms_ap']:.4f}**, AP отклонения доли энергии 2–8 кГц **{b['spectral_ratio_ap']:.4f}**. "
                  "Прокси стадии одной лабораторной серии чувствителен к выбору снимков. "
                  "[NASA IMS](https://data.nasa.gov/dataset/ims-bearings) · "
                  "[зафиксированное зеркало](https://github.com/RicardoPSLopes/IMS-DATASET/tree/24d07ee057edac93866aef41e369539dce303da0).", '']
        lines += ['Для повторения отсортируйте 984 файла test 2 по имени. Возьмите индексы `0, 20, …, 220` '
                  'и `983, 981, …, 961` с нумерацией от нуля. Сохраните только эти снимки в `ims_subset/` рядом с `ai4i2020.csv`.', '']
    lines += ['Внешние строки хранятся в `.cache/external_data/` и используются только внешними экспериментами. '
              'Опциональная аугментация отложена. Для продвижения требуется отдельный сопоставимый 4-fold OOF с сохранением '
              'качества unseen и калибровки. Отправляемые прогнозы V6 сохранены.', '',
              'Запуск: `python scripts/run_stress_tests.py`. [Агрегированные результаты](stress_test_metrics.json).', '']
    (docs / 'stress_test_report.md').write_text('\n'.join(lines), encoding='utf-8')
    (docs / 'stress_test_metrics.json').write_text(json.dumps({'internal': results, 'external': public}, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--external-dir', type=Path, default=ROOT / '.cache/external_data')
    parser.add_argument('--docs', type=Path, default=ROOT / 'docs')
    args = parser.parse_args()
    results = stress(args.data_dir, load_config(ROOT / 'configs/ml_config.yaml'))
    public = {}
    ai4i_csv = args.external_dir / 'ai4i2020.csv'
    if ai4i_csv.is_file():
        public['ai4i'] = ai4i(ai4i_csv)
    public['ims'] = ims(args.external_dir / 'ims_subset')
    write_report(results, public, args.docs)


if __name__ == '__main__':
    main()
