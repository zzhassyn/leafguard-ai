"""Causal physical features and training-only augmentation for V7 experiments."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.causal import past_history_mask, repair_cycle_ids

ROLES = ('bearing_temp_mean', 'winding_temp_mean', 'ambient_temp', 'load_pct', 'rpm',
         'current', 'pressure', 'flow', 'vib_mean', 'vib_1x', 'vib_2x', 'vib_hf')
THERMAL = ('bearing_temp_mean', 'winding_temp_mean')
TRANSFER_TYPES = {'lubrication_loss': 'gearbox', 'overload': 'pump'}


@dataclass
class TransferTriFault:
    """Two training-only heads, retaining the mechanical route for gearboxes."""

    schema: object
    heads: dict
    blend_weight = .5

    @classmethod
    def fit(cls, rows, schema, labels, *, seed=42, arm='transfer', features=None, gpu=False):
        from lightgbm import LGBMClassifier
        from src.fault_specialist import TRI_CLASSES

        X = v7_features(rows, schema) if features is None else features
        fit, y, weights = augmented_tri(X, rows, np.asarray(labels), seed, arm)
        y = np.array([TRI_CLASSES.index(label) for label in y])
        heads = {}
        for gearbox in (False, True):
            select = y != 0 if gearbox else np.ones(len(y), dtype=bool)
            if np.unique(y[select]).size < 2:
                continue
            models = [LGBMClassifier(n_estimators=220, num_leaves=9, min_child_samples=5, max_depth=5,
                                     learning_rate=.035, n_jobs=6, verbosity=-1, reg_lambda=4., random_state=seed)]
            if gpu:
                from catboost import CatBoostClassifier
                models.append(CatBoostClassifier(iterations=350, depth=4, learning_rate=.035, task_type='GPU',
                                                 verbose=False, random_seed=seed, allow_writing_files=False))
            for model in models:
                model.fit(fit.iloc[select], y[select], sample_weight=weights[select])
            heads[gearbox] = models
        return cls(schema, heads)

    def predict(self, rows, history=None, features=None):
        values = v7_features(rows, self.schema, history) if features is None else features
        column = self.schema.col('asset_type')
        is_gearbox = (rows[column].astype(str).str.lower().str.strip().eq('gearbox').to_numpy()
                      if column in rows else np.zeros(len(rows), dtype=bool))
        probabilities = np.zeros((len(rows), 3))
        for gearbox, models in self.heads.items():
            select = is_gearbox == gearbox
            if not select.any():
                continue
            for model in models:
                probabilities[np.ix_(select, model.classes_.astype(int))] += model.predict_proba(values.iloc[select]) / len(models)
        return probabilities


def v7_features(rows, schema, history=None):
    aid, date = schema.col('asset_id'), schema.col('date')
    past = history.iloc[past_history_mask(rows, history, aid, date)] if history is not None else rows.iloc[:0]
    work = pd.concat([past, rows], ignore_index=True)
    work['_date'] = pd.to_datetime(work[date])
    work = work.sort_values([aid, '_date'], kind='stable')
    cycle = repair_cycle_ids(work, aid, '_date', schema.col('days_since_repair'))
    keys = [work[aid], cycle]
    elapsed = work['_date'].groupby(keys, sort=False).diff().dt.total_seconds().div(86400).clip(lower=1)
    features = pd.DataFrame(index=work.index)
    for role in ROLES:
        col = schema.col(role)
        features[role] = pd.to_numeric(work[col], errors='coerce') if col in work else np.nan
    # Temperature rise uses measured ambient as a reference before temporal differencing.
    for role in THERMAL:
        features[role] -= features['ambient_temp']
    med = features.groupby(keys, sort=False).transform(lambda x: x.shift(1).expanding(min_periods=3).median())
    centered = features - med
    features['cycle_observations'] = work.groupby(keys, sort=False).cumcount()
    for role in (*THERMAL, 'load_pct', 'rpm', 'pressure', 'flow', 'vib_hf'):
        signal = features[role]
        grouped = signal.groupby(keys, sort=False)
        features[role + '_velocity'] = grouped.diff() / elapsed
        features[role + '_deviation'] = centered[role]
        features[role + '_mean3'] = grouped.transform(lambda x: x.rolling(3, min_periods=1).mean())
        if role in THERMAL:
            excess = centered[role].clip(lower=0) * elapsed.clip(upper=3)
            first = grouped.transform(lambda x: x.iloc[0])
            features[role + '_impulse7'] = excess.groupby(keys, sort=False).transform(
                lambda x: x.rolling(7, min_periods=1).sum())
            features[role + '_cycle_delta'] = signal - first
    features['bearing_vs_winding_velocity'] = (features['bearing_temp_mean_velocity'] - features['winding_temp_mean_velocity'])
    features['bearing_per_load_velocity'] = features['bearing_temp_mean_velocity'] / (features['load_pct_velocity'].abs() + 1)
    features['winding_per_load_velocity'] = features['winding_temp_mean_velocity'] / (features['load_pct_velocity'].abs() + 1)
    features['vib_hf_share'] = features['vib_hf'] / (features['vib_1x'].abs() + features['vib_2x'].abs() + features['vib_hf'].abs()).clip(lower=.01)
    features['pressure_flow'] = features['pressure'] * features['flow']
    features['pressure_per_rpm2'] = features['pressure'] / (features['rpm'].abs().clip(lower=100) / 1000) ** 2
    features['flow_per_rpm'] = features['flow'] / (features['rpm'].abs().clip(lower=100) / 1000)
    for role in THERMAL:
        features[role + '_per_load'] = features[role] / features['load_pct'].clip(lower=15)
    output = features.sort_index().iloc[len(past):].copy()
    output.index = rows.index
    return output.replace([np.inf, -np.inf], np.nan)


def augmented_tri(features, rows, labels, seed, arm):
    """Generate weighted feature-space examples from the training partition only."""
    rng = np.random.default_rng(seed)
    tri = np.isin(labels, ['winding_overheat', 'lubrication_loss', 'overload'])
    fault = features.iloc[tri].reset_index(drop=True)
    y = labels[tri]
    parts, targets, weights = [fault], [y], [np.ones(len(y))]
    type_col = next((col for col in ('asset_type', 'equipment_type', 'type') if col in rows), None)
    if arm in {'transfer', 'combined'} and type_col:
        types = rows[type_col].astype(str).str.lower().str.strip()
        for label, kind in TRANSFER_TYPES.items():
            donors = fault.iloc[np.flatnonzero(y == label)]
            healthy = features.iloc[np.flatnonzero((labels == 'healthy') & types.eq(kind).to_numpy())]
            if donors.empty or healthy.empty:
                continue
            n = min(36, len(donors))
            anchor = healthy.sample(n=n, replace=len(healthy) < n, random_state=seed).reset_index(drop=True)
            sample = donors.sample(n=n, random_state=seed).reset_index(drop=True)
            donor_kind = types.iloc[np.flatnonzero(tri & (labels == label))].mode().iloc[0]
            reference = features.iloc[np.flatnonzero((labels == 'healthy') & types.eq(donor_kind).to_numpy())].median()
            delta = (sample - reference).clip(lower=-(healthy.quantile(.95) - healthy.quantile(.05)) * 3,
                                               upper=(healthy.quantile(.95) - healthy.quantile(.05)) * 3, axis=1)
            synthetic = anchor + .65 * delta.fillna(0.)
            parts.append(synthetic.where(anchor.notna()))
            targets.append(np.full(n, label))
            weights.append(np.full(n, .25))
    if arm in {'jitter', 'combined'}:
        scale = (fault.quantile(.75) - fault.quantile(.25)).fillna(0.)
        noisy = fault + rng.normal(0, .035, fault.shape) * scale.to_numpy()
        parts.append(noisy.mask(rng.random(noisy.shape) < .12))
        targets.append(y)
        weights.append(np.full(len(y), .30))
        ordered = rows.assign(_pos=np.arange(len(rows))).sort_values(['asset_id', 'date'], kind='stable')
        pos = ordered['_pos'].to_numpy()
        dates = pd.to_datetime(ordered['date']).to_numpy()
        gaps = np.diff(dates).astype('timedelta64[D]').astype(int)
        dsr = pd.to_numeric(ordered['days_since_repair'], errors='coerce').to_numpy()
        aids = ordered['asset_id'].to_numpy()
        pairs = ((aids[1:] == aids[:-1]) & (labels[pos[1:]] == labels[pos[:-1]])
                 & np.isin(labels[pos[1:]], ['overload', 'lubrication_loss', 'winding_overheat', 'cavitation'])
                 & (gaps == 1) & (np.diff(dsr) >= gaps))
        onset = pd.Series(np.r_[True, (aids[1:] != aids[:-1]) | (labels[pos[1:]] != labels[pos[:-1]]) | (gaps != 1)]).cumsum()
        early = onset.groupby(onset).cumcount().to_numpy()[1:] < 4
        selected = np.flatnonzero(pairs & early)
        if len(selected):
            left, right = pos[selected], pos[selected + 1]
            keep = np.isin(labels[right], ['overload', 'lubrication_loss', 'winding_overheat'])
            parts.append(pd.DataFrame((features.iloc[left[keep]].to_numpy() + features.iloc[right[keep]].to_numpy()) / 2,
                                      columns=features.columns))
            targets.append(labels[right[keep]])
            weights.append(np.full(int(keep.sum()), .35))
    return pd.concat(parts, ignore_index=True), np.concatenate(targets), np.concatenate(weights)
