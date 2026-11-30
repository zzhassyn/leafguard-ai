"""Fit V7 research candidates on the fixed outer folds. Writes only ignored outputs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OMP_NUM_THREADS', '6')
os.environ.setdefault('MKL_NUM_THREADS', '6')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit

from scripts.audit_v7_baseline import load_baseline
from src.fault_specialist import blend_tri_faults
from src.models_gbdt import apply_fault_mask, physical_fault_mask
from src.v7_physics import TransferTriFault, v7_features
from src.validation import evaluate_predictions

ARMS = ('physics', 'transfer', 'jitter', 'external', 'combined')


def public_scores(directory):
    """Fit low-dimensional, separate external models. No raw rows enter competition training."""
    from sklearn.ensemble import IsolationForest

    uci = pd.read_csv(directory / 'ai4i2020.csv')
    uci.columns = [col.split(' [')[0] for col in uci.columns]
    # Normalize each training domain on its own healthy reference. Temperature
    # rise and relative torque/load are approximate transferable coordinates.
    thermal = np.column_stack([uci['Process temperature'] - uci['Air temperature'], uci['Torque']])
    reference = thermal[~uci['Machine failure'].astype(bool)]
    center = np.median(reference, axis=0)
    scale = np.maximum(np.std(reference, axis=0), 1e-6)
    threshold = LGBMClassifier(n_estimators=100, num_leaves=7, n_jobs=4, verbosity=-1, random_state=42)
    threshold.fit((thermal - center) / scale, (uci['OSF'] | uci['HDF']).astype(int))

    snapshots = sorted((directory / 'ims_subset').glob('2004.*'))
    if len(snapshots) < 6:
        raise ValueError('IMS reference snapshots are missing')
    vib = []
    for path in snapshots[:6]:
        signal = np.loadtxt(path, usecols=0)
        power = np.abs(np.fft.rfft((signal - signal.mean()) * np.hanning(len(signal)))) ** 2
        frequency = np.fft.rfftfreq(len(signal), 1 / 20000)
        vib.append([np.log(np.sqrt(np.mean(signal ** 2))), power[(frequency >= 2000) & (frequency < 8000)].sum() / power[1:].sum()])
    vib = np.asarray(vib)
    anomaly = IsolationForest(n_estimators=80, random_state=42).fit((vib - np.median(vib, axis=0)) / np.maximum(vib.std(axis=0), .01))
    return threshold, anomaly


def external_features(train, evaluate, healthy, auxiliary):
    thermal, vibration = auxiliary
    result = []
    for current in (train, evaluate):
        frame = current.copy()
        for cols, model, name in [(['bearing_temp_mean', 'load_pct'], thermal, 'ai4i_thermal'),
                                  (['vib_mean', 'vib_hf_share'], vibration, 'ims_anomaly')]:
            t = train.loc[healthy, cols].copy()
            values = current[cols].copy()
            if name == 'ims_anomaly':
                t.iloc[:, 0] = np.log(t.iloc[:, 0].clip(lower=1e-3))
                values.iloc[:, 0] = np.log(values.iloc[:, 0].clip(lower=1e-3))
            center, scale = t.median().fillna(0.), t.std().fillna(1.).clip(lower=.01)
            standard = ((values - center) / scale).clip(-12, 12).fillna(0.).to_numpy()
            frame[name] = model.predict_proba(standard)[:, 1] if name == 'ai4i_thermal' else -model.score_samples(standard)
        result.append(frame)
    return result


def train_candidate(tr, va, schema, history, arm, auxiliary, seed, gpu=False, base_x=None, base_v=None,
                    physical_x=None, physical_v=None):
    labels = tr.fault_7d.astype(str).to_numpy()
    X, V = physical_x, physical_v
    if X is None:
        X, V = v7_features(tr, schema), v7_features(va, schema, history)
    if base_x is not None:
        X, V = pd.concat([X, base_x], axis=1), pd.concat([V, base_v], axis=1)
    if arm in {'external', 'combined'}:
        X, V = external_features(X, V, labels == 'healthy', auxiliary)
    opts = dict(n_estimators=220, num_leaves=15, min_child_samples=12, max_depth=5,
                learning_rate=.035, n_jobs=6, verbosity=-1, reg_lambda=4., random_state=seed)
    risk = LGBMClassifier(**opts).fit(X, labels != 'healthy').predict_proba(V)[:, 1]
    pump_train, pump_eval = tr.asset_type.eq('pump').to_numpy(), va.asset_type.eq('pump').to_numpy()
    pump_labels = labels[pump_train]
    if pump_eval.any():
        pump_x, pump_y = X.iloc[pump_train], pump_labels != 'healthy'
        pump_weights = np.ones(len(pump_y))
        if arm in {'jitter', 'combined'}:
            ordered = tr.iloc[pump_train].reset_index(drop=True)
            positive = np.isin(pump_labels, ['cavitation', 'overload'])
            prev = ordered.groupby('asset_id', sort=False).shift(1)
            contiguous = (pd.to_datetime(ordered.date) - pd.to_datetime(prev.date)).dt.days.eq(1)
            age_step = ordered.days_since_repair - prev.days_since_repair
            same = ordered.fault_7d.eq(prev.fault_7d) & contiguous & age_step.ge(1)
            positions = np.flatnonzero(positive & same.to_numpy())
            if len(positions):
                arr = pump_x.to_numpy()
                synth = pd.DataFrame((arr[positions] + arr[positions - 1]) / 2, columns=pump_x.columns)
                pump_x = pd.concat([pump_x, synth], ignore_index=True)
                pump_y = np.r_[pump_y, np.ones(len(synth), dtype=bool)]
                pump_weights = np.r_[pump_weights, np.full(len(synth), .3)]
        model = LGBMClassifier(**opts).fit(pump_x, pump_y, sample_weight=pump_weights)
        risk[pump_eval] = model.predict_proba(V.iloc[pump_eval])[:, 1]

    head = TransferTriFault.fit(tr, schema, labels, seed=seed, arm=arm, features=X, gpu=gpu)
    spec = head.predict(va, features=V)
    return risk, spec


def mix(baseline, risk, specialist, kinds, classes, risk_weight, fault_weight):
    initial = baseline['risk_7d'].to_numpy()
    risk = expit((1 - risk_weight) * logit(np.clip(initial, 1e-6, 1-1e-6)) + risk_weight * logit(np.clip(risk, 1e-6, 1-1e-6)))
    old = baseline[['p__'+label for label in classes]].to_numpy()
    refined = blend_tri_faults(old, specialist, classes)
    p = apply_fault_mask((1-fault_weight)*old + fault_weight*refined, kinds, physical_fault_mask(classes))
    return risk, p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--fault-only', action='store_true', help='Preserve the V6 risk exactly')
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    args = ap.parse_args()
    train, schema, folds, oof = load_baseline(ROOT)
    classes = schema.fault_classes
    aux = public_scores(ROOT / '.cache/external_data') if set(args.arms) & {'external', 'combined'} else None
    fitted = {arm: [] for arm in args.arms}
    for fold in folds:
        tr = train.iloc[fold.train_idx].reset_index(drop=True)
        va = train.iloc[fold.val_idx].reset_index(drop=True)
        X, V = v7_features(tr, schema), v7_features(va, schema, tr)
        for arm in args.arms:
            fitted[arm].append(train_candidate(tr, va, schema, tr, arm, aux, 42+fold.fold_id, args.gpu,
                                               physical_x=X, physical_v=V))
            print(f'Fold {fold.fold_id + 1}/4: {arm} scored {len(va)} rows', flush=True)
    records = {}
    output = ROOT / '.cache/v7'
    output.mkdir(parents=True, exist_ok=True)
    for arm, parts in fitted.items():
        risk, spec = map(np.concatenate, zip(*parts))
        # Frozen coefficients for all arms; do not optimize on outer labels.
        risk, p = mix(oof, risk, spec, oof.asset_type, classes, 0. if args.fault_only else .12, .50)
        if args.fault_only:
            risk = oof.risk_7d.to_numpy(copy=True)
        fault = np.asarray(classes)[p.argmax(axis=1)]
        metrics = evaluate_predictions(oof.y_true, risk, fault, classes, unseen_mask=oof.is_unseen.to_numpy())
        pumps = oof.asset_type.eq('pump')
        metrics['ap_pump'] = evaluate_predictions(oof.y_true[pumps], risk[pumps], fault[pumps], classes)['ap']
        metrics['fault_errors'] = int((oof.y_true.ne('healthy') & oof.y_true.ne(fault)).sum())
        records[arm] = metrics
        tag = ('_gpu' if args.gpu else '') + ('_fault_only' if args.fault_only else '')
        np.savez_compressed(output / f'{arm}{tag}_oof.npz', row_id=oof.row_id.to_numpy(dtype=str), risk=risk, proba=p, specialist=spec)
    tag = ('_gpu' if args.gpu else '') + ('_fault_only' if args.fault_only else '')
    (output / f'experiment_metrics{tag}.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
