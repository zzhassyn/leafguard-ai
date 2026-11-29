import json

import pytest
import yaml
import tarfile

from src.config_validation import validate_ml_config
from src.utils import load_config


def test_brev_config_resolves_and_retains_jury_defaults():
    local = load_config('configs/ml_config.yaml')
    maximum = load_config('configs/ml_config_brev_max.yaml')
    report = validate_ml_config(maximum)
    assert report['valid']
    assert len(maximum['models']['gbdt_seeds']) == len(maximum['models']['realmlp_seeds']) == 5
    assert len(maximum['models']['nn_seeds']) == len(maximum['models']['nn_architectures']) == 3
    assert maximum['models']['nn_seq_len'] == 35
    assert maximum['models']['realmlp_epochs'] == 64
    assert maximum['models']['use_tabicl']
    assert maximum['validation']['n_temporal_folds'] == 4
    assert local['models']['gbdt_seeds'] == [42, 2026]
    assert local['ui']['risk_medium_threshold'] == maximum['ui']['risk_medium_threshold'] == .30


def test_optuna_override_is_explicit_validated_and_local(tmp_path):
    base = tmp_path / 'base.yaml'
    base.write_text(yaml.safe_dump({'models': {'gbdt_seeds': [42]}}))
    best = tmp_path / 'best.json'
    best.write_text(json.dumps({'models': {'lgbm_params': {'num_leaves': 17}}}))
    assert 'lgbm_params' not in load_config(base)['models']
    assert load_config(base, best_params_path=best)['models']['lgbm_params']['num_leaves'] == 17
    best.write_text(json.dumps({'models': {'use_temporal_nn': False}}))
    with pytest.raises(ValueError, match='parameter'):
        load_config(base, best_params_path=best)


def test_safety_validation_rejects_workshop_features_and_bad_horizons():
    cfg = load_config('configs/ml_config.yaml')
    cfg['features']['include_workshop_feature'] = True
    with pytest.raises(ValueError, match='workshop'):
        validate_ml_config(cfg)
    cfg['features']['include_workshop_feature'] = False
    cfg['validation']['embargo_days'] = 0
    with pytest.raises(ValueError, match='embargo'):
        validate_ml_config(cfg)


def test_archive_contains_only_submission_and_artifacts(tmp_path):
    from scripts.package_brev_artifacts import package_artifacts
    (tmp_path / 'artifacts').mkdir()
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'train.csv').write_text('confidential')
    (tmp_path / 'predictions.csv').write_text('submission')
    (tmp_path / 'artifacts' / 'metrics.json').write_text('{}')
    archive = package_artifacts(tmp_path)
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {'predictions.csv', 'artifacts/metrics.json'}
    (tmp_path / 'artifacts' / 'train.csv').write_text('accidental raw export')
    with pytest.raises(ValueError, match='raw data'):
        package_artifacts(tmp_path)


def test_nested_parameter_selection_receives_only_outer_training(tmp_path, monkeypatch):
    import pandas as pd
    from src.train import nested_tuned_fold_config
    from src import tune_optuna
    training = pd.DataFrame({'row_id': [1, 2, 3]})
    received = []
    monkeypatch.setattr(tune_optuna, 'prepare_folds', lambda frame, *args: received.append(frame.copy()) or ['inner'])
    monkeypatch.setattr(tune_optuna, 'run_studies', lambda *args, **kwargs: {'max_rounds': 7, 'families': {'lgbm': {'pareto_trials': [
        {'ap': .9, 'macro_f1': .8, 'params': {'num_leaves': 19}}]}}})
    config = nested_tuned_fold_config(training, None, {'models': {'use_lgbm': True}}, tmp_path, 0)
    pd.testing.assert_frame_equal(received[0], training)
    assert config['models']['lgbm_params']['num_leaves'] == 19
    assert config['models']['lgbm_params']['n_estimators'] == 7
    assert (tmp_path / 'nested_tuning' / 'outer_fold_0.json').exists()
