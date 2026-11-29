"""Align version OOF predictions, cross-fit blend weights, and gate promotion.

Usage: python -m src.blend_versions --v4-dir artifacts/v4_max

Legacy hard-label backups are readable, but cannot certify an honest score:
their full-OOF postprocessing cannot be undone from hard decisions. They are
reported and excluded from automatic promotion unless regenerated with audited
cross-fitted probabilities. No missing backup is silently treated as a model.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import importlib.util
import json
import os
import tempfile

import numpy as np
import pandas as pd

from src.postprocess import EnsemblePostProcessor
from src.utils import save_json
from src.validation import evaluate_predictions


@dataclass
class VersionPredictions:
    name: str
    oof: pd.DataFrame
    test: pd.DataFrame
    fault_classes: list[str]
    healthy_label: str
    honest: bool
    reason: str


def _check_frame(frame: pd.DataFrame, classes: list[str], oof: bool) -> None:
    required = {'row_id', 'risk_7d', 'fault_type'} | ({'fold', 'y_true'} if oof else set())
    if not required.issubset(frame):
        raise ValueError(f'Missing prediction columns: {sorted(required - set(frame))}')
    if frame.empty or frame.row_id.isna().any() or frame.row_id.duplicated().any():
        raise ValueError('Prediction row IDs must be nonempty, unique and nonmissing.')
    if not frame.risk_7d.between(0, 1).all() or not frame.fault_type.isin(classes).all():
        raise ValueError('Invalid risk or fault class; submission decisions must never be healthy.')
    if oof and (frame.fold.isna().any() or not frame.y_true.isin(classes + ['healthy']).all()):
        raise ValueError('Invalid OOF fold IDs or labels.')
    cols = ['p__' + c for c in classes]
    if all(c in frame for c in cols):
        p = frame[cols].to_numpy(float)
        if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
            raise ValueError('Invalid class probabilities.')


def load_version(path: str | Path) -> VersionPredictions:
    path = Path(path)
    summary = json.loads((path / 'cv_summary.json').read_text(encoding='utf-8'))
    classes = summary['fault_classes']
    oof = pd.read_csv(path / 'oof_predictions.csv', dtype={'row_id': str})
    test_file = path / 'test_predictions.csv'
    test = pd.read_csv(test_file if test_file.exists() else path / 'predictions.csv', dtype={'row_id': str})
    _check_frame(oof, classes, True); _check_frame(test, classes, False)
    provenance_path = path / 'oof_provenance.json'
    provenance = json.loads(provenance_path.read_text(encoding='utf-8')) if provenance_path.exists() else {}
    fold_set = set(oof.fold.unique())
    audit = provenance.get('crossfit_audit', [])
    honest = (provenance.get('postprocessing') == 'leave_one_fold_out_all_choices'
              and len(fold_set) >= 2 and {a['held_fold'] for a in audit} == fold_set
              and all(set(a['training_folds']) == fold_set - {a['held_fold']} for a in audit)
              and all('p__' + c in oof and 'p__' + c in test for c in classes))
    reason = 'audited cross-fitted probabilities' if honest else 'missing LOFO audit or full class probabilities; legacy OOF selection is not independently evaluable'
    return VersionPredictions(path.name, oof, test, classes, summary.get('healthy_label', 'healthy'), honest, reason)


def align_versions(versions: list[VersionPredictions]) -> list[VersionPredictions]:
    if not versions:
        raise ValueError('No prediction versions provided.')
    if len({v.name for v in versions}) != len(versions):
        raise ValueError('Version directory names must be unique.')
    reference = versions[0]
    aligned = []
    for version in versions:
        if version.fault_classes != reference.fault_classes or version.healthy_label != reference.healthy_label:
            raise ValueError('Version fault class order/healthy labels differ.')
        frames = []
        for kind in ('oof', 'test'):
            ref, cur = getattr(reference, kind), getattr(version, kind)
            if set(ref.row_id) != set(cur.row_id):
                raise ValueError(f'{version.name}: {kind} row IDs differ; refusing a subset comparison.')
            frames.append(cur.set_index('row_id').loc[ref.row_id].reset_index())
        oof, test = frames
        for key in ('fold', 'y_true', 'is_unseen'):
            if key in reference.oof and (key not in oof or not np.array_equal(reference.oof[key].to_numpy(), oof[key].to_numpy())):
                raise ValueError(f'{version.name}: inconsistent OOF {key}.')
        aligned.append(replace(version, oof=oof, test=test))
    return aligned


def validate_candidate(candidate: Path, test_path: str | Path, validator_path: str | Path) -> None:
    spec = importlib.util.spec_from_file_location('official_submission_validator', validator_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate(str(candidate), str(test_path))


def blend_versions(
    version_dirs: list[str | Path], output: str | Path = 'predictions.csv',
    test_path: str | Path = 'data/test.csv', validator_path: str | Path = 'starter/validate.py',
    artifacts_dir: str | Path = 'artifacts',
) -> dict:
    report = {'promoted': False, 'floors': {'ap_strictly_above': .86227, 'macro_f1_at_least': .965}, 'versions': {}, 'missing': []}
    loaded = []
    for directory in version_dirs:
        path = Path(directory)
        if not path.exists():
            report['missing'].append(str(directory)); continue
        required = [path / 'cv_summary.json', path / 'oof_predictions.csv']
        required.append(path / 'test_predictions.csv' if (path / 'test_predictions.csv').exists() else path / 'predictions.csv')
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            report['missing'].extend(missing); continue
        version = load_version(directory)
        report['versions'][str(directory)] = {'eligible': version.honest, 'reason': version.reason}
        loaded.append(version)
    # Even excluded legacy versions must agree on evaluation rows and fold IDs.
    loaded = align_versions(loaded) if loaded else []
    eligible = [v for v in loaded if v.honest]
    report_path = Path(artifacts_dir) / 'blend_report.json'
    if not eligible:
        report['reason'] = 'No version has independently cross-fitted probability exports.'
        save_json(report, report_path); return report
    reference = eligible[0]
    classes = reference.fault_classes
    pcols = ['p__' + c for c in classes]
    y = reference.oof.y_true.to_numpy()
    folds = reference.oof.fold.to_numpy()
    if len(eligible) == 1:
        # Avoid a second layer of label-dependent selection when there is only
        # one auditable version. Its OOF predictions are already cross-fitted.
        risk = reference.oof.risk_7d.to_numpy()
        faults = reference.oof.fault_type.to_numpy()
        test_risk = reference.test.risk_7d.to_numpy()
        test_prob = reference.test[pcols].to_numpy()
        test_faults = reference.test.fault_type.to_numpy()
        weights_r = weights_f = {reference.name: 1.0}
    else:
        post = EnsemblePostProcessor(classes, reference.healthy_label)
        risk, faults = post.fit(y,
            {v.name: v.oof.risk_7d.to_numpy() for v in eligible},
            {v.name: v.oof[pcols].to_numpy() for v in eligible},
            calibrate_risk=False, fold_ids_oof=folds, use_l2_stacker=False)
        test_risk, test_faults, test_prob = post.transform(
            {v.name: v.test.risk_7d.to_numpy() for v in eligible},
            {v.name: v.test[pcols].to_numpy() for v in eligible})
        weights_r, weights_f = post.risk_weights, post.fault_weights
        report['crossfit_audit'] = post.crossfit_audit_
    metrics = evaluate_predictions(y, risk, faults, classes, reference.healthy_label)
    report.update(metrics=metrics, risk_weights=weights_r, fault_weights=weights_f)
    if report['missing']:
        report['reason'] = 'A requested version backup is missing or incomplete; refusing promotion.'
        save_json(report, report_path); return report
    if metrics['ap'] <= .86227 or metrics['macro_f1_fault_only'] < .965:
        report['reason'] = 'Honest OOF metrics did not clear both promotion floors.'
        save_json(report, report_path); return report
    candidate = pd.DataFrame({'row_id': reference.test.row_id, 'risk_7d': np.clip(test_risk, 0, 1), 'fault_type': test_faults})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.v4_candidate_', suffix='.csv', dir=output.parent)
    os.close(fd)
    try:
        candidate.to_csv(temporary, index=False)
        validate_candidate(Path(temporary), test_path, validator_path)
        os.replace(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    report.update(promoted=True, reason='Both metric floors and official validation passed.', output=str(output))
    save_json(report, report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2-dir', default='artifacts/v2_backup')
    parser.add_argument('--v3-dir', default='artifacts/v3_backup')
    parser.add_argument('--v4-dir', default='artifacts/v4_max')
    parser.add_argument('--out', default='predictions.csv')
    parser.add_argument('--test-path', default='data/test.csv')
    parser.add_argument('--validator', default='starter/validate.py')
    parser.add_argument('--artifacts-dir', default='artifacts')
    args = parser.parse_args()
    report = blend_versions([args.v2_dir, args.v3_dir, args.v4_dir], args.out, args.test_path, args.validator, args.artifacts_dir)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
