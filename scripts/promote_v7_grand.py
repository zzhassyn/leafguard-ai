"""Build and optionally promote the fixed V7 fault-only candidate after exact checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.audit_v7_baseline import load_baseline
from scripts.run_v7_experiments import mix
from src.error_analysis import analyze_oof
from src.schema import merge_assets
from src.utils import load_config
from src.v7_physics import TransferTriFault
from src.validation import evaluate_predictions
from starter.validate import validate


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def passes_gate(base, candidate):
    return (candidate['ap'] >= base['ap'] and candidate['macro_f1'] >= base['macro_f1']
            and (candidate['ap'] > base['ap'] or candidate['macro_f1'] > base['macro_f1'])
            and candidate['ap_unseen'] >= base['ap_unseen']
            and candidate['macro_f1_unseen'] >= base['macro_f1_unseen'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Publish the validated local candidate')
    args = parser.parse_args()
    train, schema, _, oof = load_baseline(ROOT)
    classes = schema.fault_classes
    art = ROOT / 'artifacts'
    run = ROOT / '.cache/v7'
    out = run / 'candidate'
    out.mkdir(parents=True, exist_ok=True)
    archive = art / 'v6_grand'
    base = archive if archive.is_dir() else art
    original_prediction = ROOT / '.cache/v6_backup/predictions.csv'
    summary = json.loads((base / 'cv_summary.json').read_text(encoding='utf-8'))
    if not summary.get('oof_protocol', '').endswith('v6_grand'):
        raise ValueError('Expected the saved V6-GRAND baseline')
    checked = np.load(run / 'transfer_fault_only_oof.npz', allow_pickle=False)
    if not np.array_equal(checked['row_id'], oof.row_id.to_numpy(dtype=str)) or not np.array_equal(checked['risk'], oof.risk_7d):
        raise ValueError('Candidate row IDs and risk must exactly match V6')
    p = checked['proba']
    if p.shape != (len(oof), len(classes)) or not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError('Invalid candidate OOF probabilities')
    fault = np.asarray(classes)[p.argmax(axis=1)]
    metrics = evaluate_predictions(oof.y_true, oof.risk_7d, fault, classes, unseen_mask=oof.is_unseen.to_numpy())
    if not passes_gate(summary['oof_metrics'], metrics):
        raise ValueError(f'Candidate did not pass the promotion gate: {metrics}')
    official = ROOT / 'data/test.csv'
    cfg = load_config(ROOT / 'configs/ml_config.yaml')
    test = merge_assets(pd.read_csv(official), pd.read_csv(ROOT / 'data/assets.csv'), cfg)
    baseline = pd.read_csv(base / 'test_predictions.csv')
    original = validate(original_prediction, official)
    if not np.array_equal(test.row_id, baseline.row_id) or not np.array_equal(original.row_id, baseline.row_id):
        raise ValueError('Test and V6 prediction row IDs are misaligned')
    specialist = TransferTriFault.fit(train, schema, train.fault_7d.to_numpy())
    spec = specialist.predict(test, train)
    _, probabilities = mix(baseline, baseline.risk_7d, spec, test.asset_type, classes, 0., .5)
    submission = original.copy()
    submission['fault_type'] = np.asarray(classes)[probabilities.argmax(axis=1)]
    submission.to_csv(out / 'predictions.csv', index=False)
    checked_submission = validate(out / 'predictions.csv', official)
    if not np.array_equal(checked_submission.risk_7d, original.risk_7d):
        raise ValueError('Candidate altered the official risk calibration')
    for name, frame, probs in [('oof_predictions.csv', oof[baseline.columns.intersection(oof.columns).tolist() + ['fold', 'is_unseen', 'y_true']].copy(), p),
                               ('test_predictions.csv', submission.copy(), probabilities)]:
        frame['fault_type'] = fault if name.startswith('oof') else submission.fault_type
        for j, label in enumerate(classes):
            frame['p__' + label] = probs[:, j]
        frame.to_csv(out / name, index=False)
    ui = pd.read_parquet(base / 'ui_bundle.parquet')
    if not np.array_equal(ui.row_id, submission.row_id):
        raise ValueError('UI data is misaligned')
    ui['fault_type'] = submission.fault_type
    ui['raw_fault_type'] = submission.fault_type
    ui['display_fault_type'] = np.where(ui.risk_7d >= .30, submission.fault_type, 'healthy')
    for j, label in enumerate(classes):
        ui['prob__' + label] = probabilities[:, j]
    ui.to_parquet(out / 'ui_bundle.parquet', index=False)
    shutil.copy2(art / 'ui_schema.json', out / 'ui_schema.json')
    analysis = analyze_oof(pd.read_csv(out / 'oof_predictions.csv'), classes, schema.healthy_label, 'fault_only')
    errors = int((oof.y_true.ne('healthy') & oof.y_true.ne(fault)).sum())
    summary.update(oof_protocol='causal_4fold_v7_fault_transfer_on_saved_v6_risk', oof_metrics=metrics,
                   error_analysis=analysis, postprocessing_mode='v6_risk_plus_v7_transfer_tri_fault',
                   v7_audit={'fault_blend_weight': .5, 'risk_preserved': True, 'fault_errors': errors,
                             'v6_oof_sha256': sha(base / 'oof_predictions.csv'),
                             'candidate_oof_sha256': sha(run / 'transfer_fault_only_oof.npz')})
    summary.pop('fold_logs', None)
    for file, value in [('cv_summary.json', summary), ('error_analysis.json', analysis)]:
        (out / file).write_text(json.dumps(value, indent=2), encoding='utf-8')
    if args.apply:
        if sha(ROOT / 'predictions.csv') != sha(original_prediction):
            raise ValueError('Current submission differs from the verified V6 backup')
        archive.mkdir(exist_ok=True)
        for name in ('oof_predictions.csv', 'test_predictions.csv', 'ui_bundle.parquet', 'cv_summary.json', 'error_analysis.json'):
            target = art / name
            if not (archive / name).is_file():
                shutil.copy2(target, archive / name)
            temp = target.with_suffix(target.suffix + '.v7.tmp')
            shutil.copy2(out / name, temp)
            temp.replace(target)
        temp = ROOT / '.cache/v7/predictions.promote.csv'
        shutil.copy2(out / 'predictions.csv', temp)
        temp.replace(ROOT / 'predictions.csv')
    print(json.dumps({'applied': args.apply, 'metrics': metrics, 'fault_errors': errors,
                      'test_labels_changed': int((submission.fault_type != original.fault_type).sum()),
                      'risk_preserved': True}, indent=2))


if __name__ == '__main__':
    main()
