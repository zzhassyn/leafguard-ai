"""Same-date, same-type peer comparisons and causal repair-cycle trends."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.causal import past_history_mask, repair_cycle_ids

PEER_ROLES = {'bearing_temp': 'bearing_temp_mean', 'winding_temp': 'winding_temp_mean',
              'load_pct': 'load_pct', 'current': 'current', 'vib_hf': 'vib_hf',
              'pressure': 'pressure', 'flow': 'flow'}


def build_peer_features(rows, schema, expanded=None, history=None, history_expanded=None):
    aid, date, kind = (schema.col(role) for role in ('asset_id', 'date', 'asset_type'))

    def prepare(frame, extra):
        def numeric(role):
            col = schema.col(role)
            return (pd.to_numeric(frame[col], errors='coerce') if col in frame else
                    pd.Series(np.nan, index=frame.index, dtype=float))

        data = {key: numeric(role) for key, role in PEER_ROLES.items()}
        data['bt_crest'] = numeric('bearing_temp_max') - numeric('bearing_temp_mean')
        data['wt_crest'] = numeric('winding_temp_max') - numeric('winding_temp_mean')
        data['pump_p_curve_res'] = (extra['v8_pump_p_curve_res'].to_numpy()
                                    if extra is not None and 'v8_pump_p_curve_res' in extra else np.nan)
        values = pd.DataFrame(data, index=frame.index).replace([np.inf, -np.inf], np.nan)
        return values.reset_index(drop=True)

    def peer_z(frame, values):
        # Peers only see measurements reported in this same partition/date.
        types = frame[kind].astype(str).str.strip().str.lower().to_numpy() if kind in frame else np.repeat('', len(frame))
        groups = values.groupby([pd.to_datetime(frame[date]).dt.normalize().to_numpy(), types], sort=False)
        center = groups.transform('median')
        spread = groups.transform('quantile', q=.75) - groups.transform('quantile', q=.25)
        valid = (groups.transform('count') >= 4) & (spread > 1e-6)
        return ((values - center) / spread.where(valid)).clip(-20, 20).astype(np.float32)

    current = peer_z(rows, prepare(rows, expanded))
    before = 0
    work = rows.reset_index(drop=True).copy()
    if history is not None and len(history):
        keep = past_history_mask(rows, history, aid, date)
        prior = peer_z(history, prepare(history, history_expanded)).iloc[keep]
        before = len(prior)
        work = pd.concat([history.iloc[keep], rows], ignore_index=True)
        current = pd.concat([prior, current], ignore_index=True)
    work['_ts'] = pd.to_datetime(work[date])
    work = work.sort_values([aid, '_ts'], kind='stable')
    keys = [work[aid], repair_cycle_ids(work, aid, '_ts', schema.col('days_since_repair'))]
    current = current.loc[work.index].add_prefix('peer_z__')
    signals = current.groupby(keys, sort=False)
    means3 = signals.rolling(3, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    means7 = signals.rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    prev = signals.shift(6)
    span = (work['_ts'] - work['_ts'].groupby(keys, sort=False).shift(6)).dt.total_seconds() / 86400.
    slope = (current - prev).div(span.where(span > 0), axis=0)
    result = pd.concat([current, means3.add_suffix('__mean_3d'), means7.add_suffix('__mean_7d'),
                        slope.add_suffix('__slope_7d')], axis=1).sort_index().iloc[before:].astype(np.float32)
    result.index = rows.index
    return result
