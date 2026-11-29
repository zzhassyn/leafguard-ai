import json

import numpy as np
import pandas as pd
import pytest

from src.blend_versions import align_versions, blend_versions, load_version


CLASSES = ['a', 'b']


def _version(path, *, honest=True, perfect=True):
    path.mkdir()
    labels = np.asarray(['healthy', 'a', 'b'] * 12)
    risk = np.where(labels == 'healthy', .01, .99) if perfect else np.full(36, .5)
    oof = pd.DataFrame({'row_id': np.arange(36), 'fold': np.repeat([0, 1, 2], 12), 'is_unseen': False,
                        'y_true': labels, 'risk_7d': risk, 'fault_type': np.where(labels == 'b', 'b', 'a')})
    for label in CLASSES:
        oof['p__' + label] = np.where(oof.fault_type == label, .99, .01)
    oof.to_csv(path / 'oof_predictions.csv', index=False)
    test = oof.iloc[:3].drop(columns=['fold', 'is_unseen', 'y_true'])
    test.to_csv(path / 'test_predictions.csv', index=False)
    (path / 'cv_summary.json').write_text(json.dumps({'fault_classes': CLASSES, 'healthy_label': 'healthy'}))
    if honest:
        (path / 'oof_provenance.json').write_text(json.dumps({'postprocessing': 'leave_one_fold_out_all_choices',
            'crossfit_audit': [{'held_fold': f, 'training_folds': [g for g in range(3) if g != f]} for f in range(3)]}))
    return path


def test_alignment_restores_ids_and_rejects_mismatched_folds(tmp_path):
    one = load_version(_version(tmp_path / 'one'))
    two_path = _version(tmp_path / 'two')
    shuffled = pd.read_csv(two_path / 'oof_predictions.csv').sample(frac=1, random_state=8)
    shuffled.to_csv(two_path / 'oof_predictions.csv', index=False)
    two = load_version(two_path)
    aligned = align_versions([one, two])
    np.testing.assert_array_equal(aligned[0].oof.row_id, aligned[1].oof.row_id)
    two.oof.loc[0, 'fold'] = 9
    with pytest.raises(ValueError, match='fold'):
        align_versions([one, two])


def test_unverified_or_nonimproving_blend_preserves_submission(tmp_path):
    output = tmp_path / 'predictions.csv'; output.write_text('existing submission')
    legacy = _version(tmp_path / 'legacy', honest=False)
    report = blend_versions([legacy], output, test_path=tmp_path / 'absent.csv', artifacts_dir=tmp_path / 'reports')
    assert not report['promoted']
    assert output.read_text() == 'existing submission'
    poor = _version(tmp_path / 'poor', perfect=False)
    report = blend_versions([poor], output, test_path=tmp_path / 'absent.csv', artifacts_dir=tmp_path / 'reports')
    assert not report['promoted']
    assert output.read_text() == 'existing submission'


def test_qualifying_candidate_is_validated_before_atomic_promotion(tmp_path, monkeypatch):
    path = _version(tmp_path / 'v4')
    called = []
    monkeypatch.setattr('src.blend_versions.validate_candidate', lambda candidate, *args: called.append(pd.read_csv(candidate)))
    output = tmp_path / 'predictions.csv'
    report = blend_versions([path], output, test_path=tmp_path / 'test.csv', artifacts_dir=tmp_path / 'reports')
    assert report['promoted'] and len(called) == 1
    assert list(pd.read_csv(output).columns) == ['row_id', 'risk_7d', 'fault_type']
    assert 'healthy' not in set(pd.read_csv(output).fault_type)


def test_validator_failure_leaves_existing_submission_unchanged(tmp_path, monkeypatch):
    path = _version(tmp_path / 'v4')
    output = tmp_path / 'predictions.csv'; output.write_text('original')
    def fail(*args):
        raise ValueError('validator refused')
    monkeypatch.setattr('src.blend_versions.validate_candidate', fail)
    with pytest.raises(ValueError, match='validator'):
        blend_versions([path], output, artifacts_dir=tmp_path / 'reports')
    assert output.read_text() == 'original'


def test_missing_requested_backup_prevents_promotion_even_with_qualifying_v4(tmp_path, monkeypatch):
    path = _version(tmp_path / 'v4')
    output = tmp_path / 'predictions.csv'; output.write_text('original')
    monkeypatch.setattr('src.blend_versions.validate_candidate', lambda *args: pytest.fail('Missing backup must refuse before validation'))
    report = blend_versions([tmp_path / 'missing_v2', path], output, artifacts_dir=tmp_path / 'reports')
    assert not report['promoted']
    assert report['missing']
    assert output.read_text() == 'original'
