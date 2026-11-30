import numpy as np
import pandas as pd

from scripts.promote_v7_grand import passes_gate
from src.schema import resolve_schema
from src.v7_physics import augmented_tri, v7_features


def test_causal_temperature_velocity_ignores_future_and_resets_after_repair():
    days = pd.Timestamp('2026-01-01') + pd.to_timedelta([0, 1, 2, 3, 4], unit='D')
    rows = pd.DataFrame({'asset_id': 'a', 'date': days, 'days_since_repair': [8, 9, 10, 0, 1],
                         'bearing_temp_mean_c': [30., 33., 35., 70., 75.], 'ambient_temp_c': 20.})
    schema = resolve_schema(rows, {})
    before = v7_features(rows.iloc[:4], schema)
    after = v7_features(rows.iloc[::-1], schema).loc[before.index]
    pd.testing.assert_frame_equal(before, after)
    np.testing.assert_allclose(before.bearing_temp_mean_velocity, [np.nan, 3., 2., np.nan], equal_nan=True)
    assert before.bearing_temp_mean_cycle_delta.iloc[-1] == 0.


def test_transfer_preserves_structural_missing_values_and_weights_synthetic_rows():
    rows = pd.DataFrame({'asset_type': ['gearbox', 'motor', 'motor', 'motor', 'gearbox']})
    x = pd.DataFrame({'thermal': [51., 40., 62., 39., 52.], 'winding': [np.nan, 59., 70., 57., np.nan]})
    y = np.array(['healthy', 'healthy', 'lubrication_loss', 'healthy', 'healthy'])
    result, labels, weights = augmented_tri(x, rows, y, 42, 'transfer')
    assert list(labels) == ['lubrication_loss', 'lubrication_loss']
    assert result.winding.notna().tolist() == [True, False]
    np.testing.assert_allclose(weights, [1, .25])


def test_promotion_requires_strict_gain_and_no_unseen_regression():
    v6 = {'ap': .87, 'macro_f1': .981, 'ap_unseen': .86, 'macro_f1_unseen': .94}
    assert not passes_gate(v6, dict(v6))
    assert not passes_gate(v6, dict(v6, macro_f1=.989, ap_unseen=.855))
    assert not passes_gate(v6, dict(v6, ap=.880, macro_f1_unseen=.93))
    assert passes_gate(v6, dict(v6, macro_f1=.988, macro_f1_unseen=.96))
