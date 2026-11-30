"""Fold-local V6 physical features and conditional Tri-Fault classification."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.causal import past_history_mask, repair_cycle_ids
from src.schema import ResolvedSchema
from src.utils import LOGGER

TRI_CLASSES = ('winding_overheat', 'lubrication_loss', 'overload')
SNAP_MECH = ('load_pct', 'load_m7', 'load_max7', 'bt_over_load', 'bt_over_load_m7', 'rpm_slip', 'rpm_slip_m7')
SNAP_ELEC = SNAP_MECH + ('wt_over_load', 'wt_over_load_m7', 'bt_minus_wt', 'bt_minus_wt_m7', 'curr_over_nom', 'curr_over_nom_m7')
HISTORY_MECH = ('load_m14', 'load_ewm3_14', 'load_vs_past', 'load_vs_past_m7', 'bt_vs_past',
                'bt_vs_past_m7', 'rpm_vs_past', 'rpm_vs_past_m7', 'bt_per_load_shift')
HISTORY_ELEC = HISTORY_MECH + ('wt_vs_past', 'wt_vs_past_m7', 'curr_vs_past', 'curr_vs_past_m7',
                               'bt_over_wt_past', 'bt_over_wt_past_m7', 'wt_per_load_shift')


def build_tri_features(rows: pd.DataFrame, schema: ResolvedSchema,
                       history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return physical measurements in input order, with history confined to the repair cycle."""
    aid, date = schema.col('asset_id'), schema.col('date')
    past = history.iloc[past_history_mask(rows, history, aid, date)] if history is not None else rows.iloc[:0]
    work = pd.concat([past, rows], ignore_index=True, sort=False)
    work['__date'] = pd.to_datetime(work[date])
    work = work.sort_values([aid, '__date'], kind='stable')
    cycle = repair_cycle_ids(work, aid, '__date', schema.col('days_since_repair'))
    groups = [work[aid], cycle]

    def signal(role: str) -> pd.Series:
        col = schema.col(role)
        if col not in work:
            return pd.Series(np.nan, index=work.index, dtype=float)
        vals = pd.to_numeric(work[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        return vals.groupby(groups, sort=False).ffill(limit=3)

    def roll(values: pd.Series, window: int = 7, op: str = 'mean') -> pd.Series:
        return values.groupby(groups, sort=False).transform(lambda group: getattr(group.rolling(window, min_periods=1), op)())

    def smooth(values: pd.Series, span: int) -> pd.Series:
        return values.groupby(groups, sort=False).transform(lambda group: group.ewm(span=span, adjust=False).mean())

    load, ambient = signal('load_pct'), signal('ambient_temp')
    bearing, winding = signal('bearing_temp_mean'), signal('winding_temp_mean')
    rpm, nominal_rpm = signal('rpm'), signal('nominal_rpm')
    current_ratio = signal('current') / signal('nominal_current').clip(lower=1e-3)
    safe_load = load.clip(lower=15)
    signals = {
        'bt_over_load': (bearing - ambient) / safe_load,
        'wt_over_load': (winding - ambient) / safe_load,
        'bt_minus_wt': bearing - winding,
        'curr_over_nom': current_ratio,
        'rpm_slip': (nominal_rpm - rpm) / nominal_rpm.clip(lower=1),
    }
    features = {'load_pct': load, 'load_m7': roll(load), 'load_m14': roll(load, 14),
                'load_max7': roll(load, op='max'), 'load_ewm3_14': smooth(load, 3) - smooth(load, 14)}
    for name, values in signals.items():
        features[name], features[name + '_m7'] = values, roll(values)
    for name, values in {'load': load, 'bt': bearing - ambient, 'wt': winding - ambient,
                         'rpm': rpm, 'curr': current_ratio}.items():
        baseline = values.groupby(groups, sort=False).transform(
            lambda group: group.shift(14).expanding(min_periods=5).median())
        dev = values - baseline
        features[name + '_vs_past'], features[name + '_vs_past_m7'] = dev, roll(dev)
    for suffix in ('', '_m7'):
        features['bt_over_wt_past' + suffix] = features['bt_vs_past' + suffix] - features['wt_vs_past' + suffix]
    for name in ('bt', 'wt'):
        features[name + '_per_load_shift'] = features[name + '_vs_past'] / (features['load_vs_past'].abs() + 5)
    result = pd.DataFrame(features).sort_index().iloc[len(past):].copy()
    result.index = rows.index
    return result


def _types(rows: pd.DataFrame, schema: ResolvedSchema) -> np.ndarray:
    col = schema.col('asset_type')
    return rows[col].astype(str).str.strip().str.lower().to_numpy() if col in rows else np.full(len(rows), '')


@dataclass
class _Head:
    columns: tuple[str, ...]
    medians: pd.Series
    models: list[tuple[Any, float, str]]

    @classmethod
    def fit(cls, features: pd.DataFrame, labels: np.ndarray, columns: tuple[str, ...],
            cfg: dict, seed: int) -> _Head | None:
        if np.unique(labels).size < 2:
            return None
        # CatBoost rejects inputs where every column is constant or missing.
        columns = tuple(c for c in columns if features[c].nunique(dropna=False) > 1)
        if not columns:
            return None
        raw = features.loc[:, list(columns)]
        medians = raw.median().fillna(0.)
        for col in columns:
            if 'past' in col or 'load_shift' in col:
                medians[col] = 0.
        filled = raw.fillna(medians)
        fast = cfg.get('tri_fast', False)
        models = [
            (CatBoostClassifier(iterations=35 if fast else 350, depth=4, learning_rate=.035,
                                l2_leaf_reg=6, auto_class_weights='Balanced', verbose=False,
                                allow_writing_files=False, thread_count=int(cfg.get('tri_threads', 2)),
                                random_seed=seed).fit(raw, labels), .24, 'raw'),
            (HistGradientBoostingClassifier(max_iter=20 if fast else 140, max_depth=3,
                                            learning_rate=.04, min_samples_leaf=8,
                                            l2_regularization=3, random_state=seed).fit(raw, labels), .21, 'raw'),
            (make_pipeline(StandardScaler(), LogisticRegression(C=.4, max_iter=500, class_weight='balanced'))
             .fit(filled, labels), .15, 'filled'),
        ]
        checkpoint = cfg.get('tabicl_model_path')
        if cfg.get('tri_use_tabicl', False) and checkpoint and Path(checkpoint).is_file():
            from src.models_sota import _HAS_CUDA, _LocalTabICLHead
            if _HAS_CUDA:
                try:
                    from tabicl import TabICLClassifier
                    model = TabICLClassifier(model_path=checkpoint, allow_auto_download=False, device='cuda',
                                             n_estimators=16, batch_size=2, random_state=seed)
                    model.fit(filled.to_numpy(dtype=np.float32), labels)
                    models.append((_LocalTabICLHead(checkpoint, model.classes_, _model=model), .4, 'tabicl'))
                except (ImportError, OSError, ValueError, RuntimeError) as exc:
                    LOGGER.warning('Optional Tri-Fault TabICL fit skipped: %s', exc)
        return cls(columns, medians, models)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        result = np.zeros((len(features), len(TRI_CLASSES)))
        if features.empty:
            return result
        raw = features.loc[:, list(self.columns)]
        filled = raw.fillna(self.medians)
        weight_total = 0.
        for model, weight, input_kind in self.models:
            try:
                inputs = raw if input_kind == 'raw' else filled
                if input_kind == 'tabicl':
                    inputs = filled.to_numpy(dtype=np.float32)
                proba = model.predict_proba(inputs)
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                if input_kind != 'tabicl':
                    raise
                LOGGER.warning('Optional Tri-Fault TabICL prediction skipped: %s', exc)
                continue
            result[:, np.asarray(model.classes_, dtype=int)] += weight * proba
            weight_total += weight
        return result / weight_total


@dataclass
class TriFaultSpecialist:
    schema: ResolvedSchema
    snap_mech: _Head | None
    snap_elec: _Head | None
    hist_mech: _Head | None
    hist_elec: _Head | None

    @classmethod
    def fit(cls, rows: pd.DataFrame, labels: np.ndarray, schema: ResolvedSchema,
            cfg: dict, seed: int) -> TriFaultSpecialist | None:
        if not set(TRI_CLASSES).issubset(schema.fault_classes) or np.unique(labels[np.isin(labels, TRI_CLASSES)]).size < 2:
            return None
        features = build_tri_features(rows, schema)
        mech = np.isin(labels, TRI_CLASSES[1:])
        elec = np.isin(labels, TRI_CLASSES) & (_types(rows, schema) != 'gearbox')
        model_cfg = cfg.get('models', {})

        def fit_head(mask: np.ndarray, columns: tuple[str, ...]) -> _Head | None:
            encoded = np.array([TRI_CLASSES.index(label) for label in labels[mask]], dtype=int)
            return _Head.fit(features.iloc[mask], encoded, columns, model_cfg, seed)

        return cls(schema, fit_head(mech, SNAP_MECH), fit_head(elec, SNAP_ELEC),
                   fit_head(mech, SNAP_MECH + HISTORY_MECH), fit_head(elec, SNAP_ELEC + HISTORY_ELEC))

    def predict(self, rows: pd.DataFrame, history: pd.DataFrame | None = None) -> np.ndarray:
        features = build_tri_features(rows, self.schema, history)
        gearbox = _types(rows, self.schema) == 'gearbox'
        has_history = np.isfinite(features['load_vs_past'].to_numpy())
        result = np.zeros((len(rows), len(TRI_CLASSES)))
        for mask, snapshot, long in ((gearbox, self.snap_mech, self.hist_mech),
                                     (~gearbox, self.snap_elec, self.hist_elec)):
            if snapshot is None:
                continue
            result[mask] = snapshot.predict(features.iloc[mask])
            warm = mask & has_history
            if long is not None and warm.any():
                result[warm] = .35 * result[warm] + .65 * long.predict(features.iloc[warm])
        return result


def blend_tri_faults(base: np.ndarray, specialization: np.ndarray, classes: list[str]) -> np.ndarray:
    """Redistribute the base model's tri-class mass, leaving every other class untouched."""
    idx = [classes.index(label) for label in TRI_CLASSES]
    out = base.copy()
    tri = base[:, idx]
    usable = specialization.sum(axis=1) > 0
    tri[usable] = .2 * tri[usable] + .8 * specialization[usable] * tri[usable].sum(axis=1, keepdims=True)
    out[:, idx] = tri
    return out


def refine_fault_families(families: dict[str, np.ndarray], specialist: Any,
                          rows: pd.DataFrame, history: pd.DataFrame | None,
                          asset_types: np.ndarray, mask_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    from src.models_gbdt import apply_fault_mask

    prediction = specialist.predict(rows, history)
    transfer_weight = getattr(specialist, 'blend_weight', 1.)
    return {name: apply_fault_mask((1-transfer_weight)*probs + transfer_weight*blend_tri_faults(probs, prediction, specialist.schema.fault_classes),
                                   asset_types, mask_map) for name, probs in families.items()}
