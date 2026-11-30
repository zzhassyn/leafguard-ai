import numpy as np
import pandas as pd

from src.models_nn import build_fold_auxiliary_targets
from src.peer_features import build_peer_features
from src.schema import resolve_schema


def sample_peers():
    return pd.DataFrame([{'asset_id': f'a{i}', 'asset_type': 'pump', 'date': pd.Timestamp('2026-01-01') + pd.Timedelta(day, unit='D'),
                          'days_since_repair': day if day < 7 else day-7,
                          'load_pct': 50 + i * 5 + day} for day in range(10) for i in range(4)])


def test_peer_features_ignore_future_and_asset_labels_and_keep_input_order():
    rows = sample_peers()
    schema = resolve_schema(rows, {})
    expected = build_peer_features(rows.iloc[:24], schema)
    renamed = rows.sample(frac=1, random_state=19).assign(asset_id=lambda x: x.asset_id.map({'a0': 'z', 'a1': 'p', 'a2': 'c', 'a3': 'b'}))
    renamed.loc[renamed.index >= 24, 'load_pct'] = 999.
    actual = build_peer_features(renamed, schema).loc[expected.index]
    pd.testing.assert_frame_equal(expected, actual)
    assert np.isfinite(expected['peer_z__load_pct']).all()


def test_peer_small_batch_and_repair_boundary():
    rows = sample_peers()
    schema = resolve_schema(rows, {})
    features = build_peer_features(rows, schema)
    assert features.loc[28:31, 'peer_z__load_pct__slope_7d'].isna().all()
    assert build_peer_features(rows.iloc[[0]], schema).isna().all().all()


def test_horizon21_masks_incomplete_followup():
    rows = pd.DataFrame({'asset_id': 'a', 'date': pd.date_range('2026-01-01', periods=24), 'days_since_repair': range(24)})
    schema = resolve_schema(rows, {})
    y = np.repeat('healthy', len(rows))
    _, masks = build_fold_auxiliary_targets(rows, y, schema, extra_horizons=(21,))
    assert masks['fault_21d'].tolist() == [True]*4 + [False]*20


def test_v9_gate_rejects_worse_pump_ap_or_calibration():
    from scripts.promote_v9_grand import passes

    base = dict(ap=.875, macro_f1=.99, ap_unseen=.862, macro_f1_unseen=.978, pump_ap=.841, brier=.007)
    assert not passes(base, {**base, 'ap': .877, 'pump_ap': .840})
    assert not passes(base, {**base, 'macro_f1': .995, 'brier': .0071})
    assert not passes(base, base)
    assert passes(base, {**base, 'macro_f1': .995})
    assert passes(base, {**base, 'macro_f1': .995, 'ap': .874})


def test_v9_forward_selection_ignores_held_labels_and_enforces_embargo():
    from scripts.promote_v9_grand import forward_select

    cases = np.tile(['overload', 'healthy', 'overload', 'healthy'], 20)
    frame = pd.DataFrame({'fold': np.repeat([0, 1], 40), 'y_true': cases,
                          'asset_type': 'pump', 'is_unseen': np.tile([True, True, False, False], 20),
                          'date': pd.date_range('2026-01-01', periods=20).repeat(4)})
    risks = {'v8': np.full(len(frame), .5), 'expert': np.where(cases == 'healthy', .1, .9)}
    p = {'v8': np.ones((len(frame), 1))}
    _, _, audit, _ = forward_select(frame, risks, p, ['overload'])
    held = frame.fold.eq(1)
    frame.loc[held, 'y_true'] = np.where(frame.loc[held, 'y_true'].eq('healthy'), 'overload', 'healthy')
    _, _, changed, _ = forward_select(frame, risks, p, ['overload'])

    assert audit[0]['risk'] == 'v8'
    assert audit[1]['selection_rows'] == 12
    assert audit[1]['risk'] == changed[1]['risk'] == 'expert'


def test_peer_pipeline_preserves_feature_schema_for_singleton_new_asset():
    from src.features import CausalFeatureEngine

    rows = sample_peers().assign(fault_7d='healthy')
    schema = resolve_schema(rows, {})
    engine = CausalFeatureEngine(schema, {'features': {'use_same_date_peers': True}})
    train, _ = engine.fit_transform(rows)
    target = rows.tail(1).assign(asset_id='unseen')
    predicted, _ = engine.transform(target, history_df=rows)
    assert list(train) == list(predicted) == engine.feature_columns
    assert predicted.columns.is_unique
    assert np.isnan(predicted['peer_z__load_pct'].iloc[0])
