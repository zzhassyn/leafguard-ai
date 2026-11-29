import numpy as np
import pandas as pd
import pytest

from src.postprocess import EnsemblePostProcessor, causal_ewm_risk


def _fixture():
    rng = np.random.default_rng(81)
    n = 72
    y = np.asarray(['healthy', 'a', 'b'] * 24, dtype=object)
    risk = {'lgbm': rng.uniform(.05, .95, n), 'realmlp_prox': rng.uniform(.05, .95, n),
            'snap_lgbm': rng.uniform(.05, .95, n)}
    fault = {'lgbm_cond': rng.dirichlet([2, 2], n), 'realmlp_cond': rng.dirichlet([2, 2], n)}
    meta = pd.DataFrame({'asset_id': ['x'] * n, 'date': pd.date_range('2025-01-01', periods=n), 'days_since_repair': np.arange(n)})
    return y, risk, fault, meta, np.repeat([0, 1, 2], 24)


@pytest.mark.parametrize('use_stacker', [False, True])
def test_all_meta_choices_exclude_held_fold_labels(use_stacker):
    y, r, f, meta, folds = _fixture()
    def fit(labels):
        p = EnsemblePostProcessor(['a', 'b'], weight_trials=4, optimizer_maxiter=8)
        risk, faults = p.fit(labels, r, f, meta_oof=meta, fold_ids_oof=folds,
                            obs_days_oof=np.tile(np.arange(24), 3), use_l2_stacker=use_stacker)
        return p, risk, faults
    original, risk, faults = fit(y)
    changed_y = y.copy()
    changed_y[folds == 0] = np.where(y[folds == 0] == 'a', 'healthy', 'a')
    changed, changed_risk, changed_faults = fit(changed_y)
    np.testing.assert_array_equal(risk[folds == 0], changed_risk[folds == 0])
    np.testing.assert_array_equal(faults[folds == 0], changed_faults[folds == 0])
    np.testing.assert_array_equal(original.oof_fault_probs_[folds == 0], changed.oof_fault_probs_[folds == 0])
    assert original.risk_threshold == 0.0
    assert all(row['held_fold'] not in row['training_folds'] for row in original.crossfit_audit_)


def test_smoothing_is_causal_and_resets_at_repairs_and_folds():
    meta = pd.DataFrame({'asset_id': ['a'] * 6, 'date': pd.date_range('2025-01-01', periods=6), 'days_since_repair': [4, 5, 0, 1, 2, 3]})
    p = np.array([.1, .9, .2, .8, .3, .7])
    smoothed = causal_ewm_risk(p, meta, .5, fold_ids=np.array([0, 0, 0, 0, 1, 1]))
    np.testing.assert_allclose(smoothed, [.1, .5, .2, .5, .3, .5])
    changed = p.copy(); changed[3:] = 1.0
    np.testing.assert_array_equal(causal_ewm_risk(changed, meta, .5)[:3], causal_ewm_risk(p, meta, .5)[:3])


def test_missing_optional_winning_family_falls_back_to_available_models():
    post = EnsemblePostProcessor(['a', 'b'], risk_weights={'tabicl': 1., 'lgbm': 0.},
                                 fault_weights={'tabicl': 1., 'lgbm': 0.})
    risk, faults, probs = post.transform({'lgbm': np.array([.2, .8])},
                                         {'lgbm': np.array([[.9, .1], [.1, .9]])})
    np.testing.assert_allclose(risk, [.2, .8])
    np.testing.assert_allclose(probs, [[.9, .1], [.1, .9]])
    assert faults.tolist() == ['a', 'b']
