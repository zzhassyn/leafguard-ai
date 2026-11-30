import numpy as np
import pandas as pd

from src.models_gbdt import apply_fault_mask, compute_asset_type_fault_mask
from src.schema import ResolvedSchema, resolve_schema


def test_feasibility_does_not_require_observed_type_fault_pairs():
    classes = ['winding_overheat', 'lubrication_loss', 'overload', 'cavitation']
    train = pd.DataFrame({'asset_type': ['gearbox', 'motor'], 'fault_7d': ['overload', 'overload']})
    schema = ResolvedSchema(mapping={'asset_type': 'asset_type', 'target': 'fault_7d'}, fault_classes=classes)
    types = np.array(['gearbox', 'pump', 'fan', 'unrecognized'])
    result = apply_fault_mask(np.full((4, 4), .25), types, compute_asset_type_fault_mask(train, schema))
    np.testing.assert_allclose(result, [[0, .5, .5, 0], [.25]*4, [1/3, 1/3, 1/3, 0], [.25]*4])
    zeros = apply_fault_mask(np.array([[1., 0., 0., 0.]]), types[:1], compute_asset_type_fault_mask(train, schema))
    np.testing.assert_allclose(zeros, [[0, .5, .5, 0]])


def test_tri_features_route_short_history_and_ignore_future_and_pre_repair():
    from src.fault_specialist import build_tri_features

    history = pd.DataFrame({'asset_id': 'a', 'date': pd.date_range('2025-01-01', periods=24),
                            'load_pct': 60., 'days_since_repair': np.arange(100, 124)})
    rows = pd.DataFrame({'asset_id': ['a', 'new'], 'date': pd.Timestamp('2025-01-25'),
                         'load_pct': [80., 50.], 'days_since_repair': [124, 0]})
    schema = resolve_schema(history, {})
    future = history.tail(1).assign(date=pd.Timestamp('2025-01-28'), load_pct=900.)
    ordered = build_tri_features(rows, schema, history)
    shuffled = build_tri_features(rows.iloc[::-1], schema, pd.concat([future, history.iloc[::-1]]))
    pd.testing.assert_frame_equal(ordered, shuffled.loc[ordered.index])
    assert ordered.load_vs_past.iloc[0] == 20.
    assert np.isnan(ordered.load_vs_past.iloc[1])
    reset = build_tri_features(rows.assign(days_since_repair=0), schema, history)
    assert reset.load_vs_past.isna().all()
    np.testing.assert_allclose(reset.load_m7, rows.load_pct)


def test_tri_specialist_serializes_with_sparse_classes_and_preserves_other_fault_mass(tmp_path):
    import joblib
    from src.fault_specialist import TriFaultSpecialist, blend_tri_faults

    types = np.repeat(['motor', 'gearbox'], 24)
    y = np.tile(np.repeat(['overload', 'lubrication_loss'], 12), 2)
    rows = pd.DataFrame({'asset_id': types, 'asset_type': types,
                         'date': np.tile(pd.date_range('2025-01-01', periods=24), 2),
                         'load_pct': np.where(y == 'overload', 95., 40.)})
    classes = ['overload', 'bearing_wear', 'winding_overheat', 'lubrication_loss']
    schema = resolve_schema(rows, {'fault_classes': classes})
    specialist = TriFaultSpecialist.fit(rows, y, schema, {'models': {'tri_fast': True}}, seed=42)
    path = tmp_path / 'specialist.joblib'
    joblib.dump(specialist, path)
    cold = rows.iloc[[0, 25]].assign(asset_id=['new1', 'new2'])
    special = joblib.load(path).predict(cold)
    assert special.shape == (2, 3)
    np.testing.assert_allclose(special.sum(axis=1), 1)
    assert (special[:, 0] == 0).all()
    base = np.tile([.15, .6, .1, .15], (2, 1))
    result = blend_tri_faults(base, special, classes)
    np.testing.assert_allclose(result[:, 1], .6)
    np.testing.assert_allclose(result.sum(axis=1), 1)
    assert (result[:, 0] > result[:, 3]).all()


def test_local_tabicl_limits_gpu_batches_and_preserves_chunk_order(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src import models_sota

    seen, releases = [], []

    class Head:
        batch_size = 16

        def predict_proba(self, rows):
            assert self.batch_size == 2
            assert rows.flags.c_contiguous
            seen.append(len(rows))
            return np.column_stack([1 - rows[:, 0], rows[:, 0]])

    checkpoint = tmp_path / 'local.ckpt'
    checkpoint.touch()
    monkeypatch.setattr(models_sota, '_HAS_CUDA', True)
    monkeypatch.setattr(models_sota.importlib, 'import_module', lambda _: None)
    monkeypatch.setattr(models_sota, 'torch', SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: releases.append(1))))
    rows = np.linspace(0, 1, 6003).reshape(-1, 1)
    head = models_sota._LocalTabICLHead(str(checkpoint), np.arange(2), _model=Head())
    result = head.predict_proba(rows)
    assert seen == [3000, 3000, 3]
    assert len(releases) == 3
    np.testing.assert_array_equal(result[:, 1], rows[:, 0])
