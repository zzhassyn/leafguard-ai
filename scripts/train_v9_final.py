"""Train V9 families on private labeled folds and export aligned predictions."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.models_gbdt import build_smooth_proximity_target
from src.models_nn import build_fold_auxiliary_targets, fit_temporal_nn_fold
from src.peer_features import build_peer_features
from src.schema import merge_assets, resolve_schema
from src.utils import load_config, seed_everything
from src.v7_physics import TransferTriFault
from src.validation import make_temporal_unseen_folds


def probabilities(model, x, y, v, weights=None):
    levels, indices = np.unique(y, return_inverse=True)
    if not len(levels):
        return np.zeros(len(v))
    if len(levels) == 1:
        return np.full(len(v), float(levels[0]))
    model.fit(x, indices, sample_weight=weights)
    return model.predict_proba(v)[:, 1]


def pump_heads(train, target, X, V, labels, top, params, fallback):
    pump_tr = train.asset_type.eq('pump').to_numpy()
    pump_va = target.asset_type.eq('pump').to_numpy()
    prefix = ('v8_', 'peer_z__pressure', 'peer_z__flow', 'peer_z__pump')
    cols = list(dict.fromkeys([c for c in X if c.startswith(prefix)] + top[:55]))
    out = {}
    for fault in ('cavitation', 'overload'):
        result = fallback.copy()
        if pump_va.any():
            result[pump_va] = probabilities(LGBMClassifier(**params), X.loc[pump_tr, cols],
                                             labels[pump_tr] == fault, V.loc[pump_va, cols])
        out['risk_pump_' + fault] = result
    return out


def tri_partition(train, target, schema, seed, checkpoint=None):
    from sklearn.ensemble import ExtraTreesClassifier

    from src.fault_specialist import TRI_CLASSES
    from src.v7_physics import augmented_tri, v7_features

    def thermal_features(rows, history=None):
        physical = v7_features(rows, schema, history)
        peer = build_peer_features(rows, schema, history=history)
        columns = ('load_pct', 'current', 'bearing_temp', 'winding_temp', 'bt_crest', 'wt_crest')
        return pd.concat([physical, peer.loc[:, peer.columns.str.startswith(tuple('peer_z__' + c for c in columns))]], axis=1)

    X, V = thermal_features(train), thermal_features(target, train)
    fit, labels, weights = augmented_tri(X, train, train.fault_7d.to_numpy(), seed, 'transfer')
    codes = np.array([TRI_CLASSES.index(label) for label in labels], dtype=int)
    gearbox = target.asset_type.eq('gearbox').to_numpy()
    out = {name: np.zeros((len(V), len(TRI_CLASSES))) for name in ('tri_peer_xgb', 'tri_peer_extra')}
    if checkpoint:
        from tabicl import TabICLClassifier

        from scripts.train_v8_l4 import _chunked_tabicl_proba

        out['tri_peer_tabicl'] = np.zeros((len(V), len(TRI_CLASSES)))
    for route in (False, True):
        train_mask = codes != 0 if route else np.ones(len(codes), dtype=bool)
        target_mask = gearbox == route
        levels, indices = np.unique(codes[train_mask], return_inverse=True)
        if len(levels) < 2 or not target_mask.any():
            continue
        data = fit.iloc[train_mask]
        data = data.loc[:, data.notna().sum() >= 10]
        incoming = V.loc[target_mask, data.columns]
        med = data.median()
        clean, clean_incoming = data.fillna(med), incoming.fillna(med)
        xgb = XGBClassifier(n_estimators=260, max_depth=4, learning_rate=.04, reg_lambda=4,
                            tree_method='hist', n_jobs=5, random_state=seed)
        extra = ExtraTreesClassifier(n_estimators=320, max_depth=7, min_samples_leaf=3,
                                     n_jobs=5, random_state=seed)
        xgb.fit(data, indices, sample_weight=weights[train_mask])
        extra.fit(clean, indices, sample_weight=weights[train_mask])
        slots = np.ix_(target_mask, levels)
        out['tri_peer_xgb'][slots] = xgb.predict_proba(incoming)
        out['tri_peer_extra'][slots] = extra.predict_proba(clean_incoming)
        if checkpoint:
            model = TabICLClassifier(model_path=checkpoint, allow_auto_download=False, device='cuda',
                                     n_estimators=32, batch_size=2, random_state=seed)
            model.fit(np.ascontiguousarray(clean.to_numpy(dtype=np.float32)), indices)
            out['tri_peer_tabicl'][slots] = _chunked_tabicl_proba(
                model, np.ascontiguousarray(clean_incoming.to_numpy(dtype=np.float32)), chunk=1000)
            del model
            gc.collect()
    return out


def partition(train, target, schema, cfg, seed, *, gpu, tabicl, local, pump_control=False):
    from scripts.train_v8_l4 import (build_v8_full_features, make_infold_early_ramp_and_dropout_aug,
                                    select_top_features_by_gain)

    X, V = build_v8_full_features(train, target, schema, cfg, seed)
    if not pump_control:
        X = pd.concat([X, build_peer_features(train, schema, X)], axis=1)
        V = pd.concat([V, build_peer_features(target, schema, V, train, X)], axis=1)
    print(f'Features ready: {X.shape[1]} columns', flush=True)
    y = train.fault_7d.to_numpy(dtype=str)
    prox, _ = build_smooth_proximity_target(train, y, schema)
    top = select_top_features_by_gain(X, prox, list(X.columns), 130, seed)
    lgb = dict(n_estimators=300, learning_rate=.045, max_depth=5, num_leaves=23,
               n_jobs=8, verbosity=-1, random_state=seed, reg_lambda=4)
    if pump_control:
        return pump_heads(train, target, X, V, y, top, lgb, np.zeros(len(V)))
    p7 = y != schema.healthy_label
    prox_sharp, _ = build_smooth_proximity_target(train, y, schema, sharp=True)
    classes = [schema.healthy_label, *schema.fault_classes]
    codes = np.array([classes.index(fault) for fault in y])
    aug, _, _, code_aug, weights = make_infold_early_ramp_and_dropout_aug(train, X, y, prox_sharp, prox, codes, top, seed)
    aug7 = code_aug > 0
    out = {}
    out['risk_tail_lgb'] = probabilities(LGBMClassifier(**lgb), aug, aug7, V[top],
                                         weights * np.where(aug7, 1. + 2. * np.r_[prox, np.full(len(aug)-len(X), .3)], 1.))
    aux, masks = build_fold_auxiliary_targets(train, y, schema, extra_horizons=(21,))
    for days, factory in ((3, 'lgb'), (14, 'cat'), (21, 'xgb')):
        response, valid = aux[f'fault_{days}d'], masks[f'fault_{days}d']
        if factory == 'cat':
            model = CatBoostClassifier(iterations=280, depth=5, learning_rate=.05, verbose=False,
                                       task_type='GPU' if gpu else 'CPU', thread_count=8, allow_writing_files=False)
        elif factory == 'xgb':
            model = XGBClassifier(n_estimators=280, max_depth=5, learning_rate=.05, tree_method='hist',
                                  device='cuda' if gpu else 'cpu', n_jobs=8, random_state=seed)
        else:
            model = LGBMClassifier(**lgb)
        out[f'risk_horizon_{days}'] = probabilities(model, X.loc[valid, top], response[valid], V[top])
    survival = np.ones(len(V))
    for left, right in ((0, 3), (3, 7), (7, 14), (14, 21)):
        known = masks[f'fault_{right}d'].copy()
        if left:
            known &= masks[f'fault_{left}d'] & (aux[f'fault_{left}d'] == 0)
        hazard = probabilities(LGBMClassifier(**lgb), X.loc[known, top], aux[f'fault_{right}d'][known], V[top])
        survival *= 1 - hazard
        out[f'risk_hazard_{right}'] = 1 - survival
    out.update(pump_heads(train, target, X, V, y, top, lgb, out['risk_tail_lgb']))
    print('GBDT hazard, weighted risk and pump heads ready', flush=True)

    tri_cols = [c for c in X if c.startswith(('v7__', 'v8_bt_', 'v8_wt_', 'v8_coupling_', 'peer_z__load',
                                             'peer_z__current', 'peer_z__bearing', 'peer_z__winding'))]
    tri = TransferTriFault.fit(train, schema, y, seed=seed, features=X[tri_cols], gpu=gpu)
    out['tri_peer_transfer'] = tri.predict(target, features=V[tri_cols])
    if not local:
        nn_cols = list(dict.fromkeys(top[:92] + [c for c in X if c.startswith('peer_z__')]))
        nn_cfg = {'models': {'nn_architectures': ['tcn_gru_attention', 'multiscale_resnet'],
                             'nn_seeds': [seed, seed + 53], 'nn_epochs': 16, 'nn_seq_len': 24,
                             'nn_hidden_dim': 64, 'nn_batch_size': 512, 'nn_feature_columns': nn_cols,
                             'nn_multi_horizon': True, 'nn_swa': True, 'nn_amp': True, 'nn_v9_joint_loss': True}}
        model = fit_temporal_nn_fold(train, X, y, None, None, None, schema, nn_cfg, seed=seed)
        for name, (risk, fault) in model.predict_by_family(target, V, schema, train, X).items():
            out[f'risk_nn_{name}'], out[f'fault_nn_{name}'] = risk, fault
        print('Temporal seed bags ready', flush=True)
        del model
    if tabicl:
        from tabicl import TabICLClassifier
        import torch
        from src.models_sota import _LocalTabICLHead, _prepare_clean_view

        cols, x, med = _prepare_clean_view(X, top)
        v = V[cols].to_numpy(dtype=np.float32, copy=True)
        invalid = ~np.isfinite(v)
        v[invalid] = med[np.where(invalid)[1]]
        rng = np.random.default_rng(seed)
        for name, labels, n_classes in [('binary', p7.astype(int), 2), ('joint', codes, len(classes))]:
            total = np.zeros((len(V), n_classes))
            for bag in range(3):
                choose = rng.choice(len(X), min(len(X), 20_000), replace=False)
                model = TabICLClassifier(model_path=tabicl, allow_auto_download=False, device='cuda',
                                         n_estimators=16, batch_size=2, random_state=seed + bag)
                model.fit(x[choose], labels[choose])
                wrapped = _LocalTabICLHead(tabicl, model.classes_, _model=model)
                total[:, model.classes_.astype(int)] += wrapped.predict_proba(v) / 3
                del wrapped, model
                gc.collect()
                torch.cuda.empty_cache()
                print(f'TabICL {name}: bag {bag + 1}/3', flush=True)
            out['risk_tabicl_' + name] = 1 - total[:, 0]
            if name == 'joint':
                out['fault_tabicl_joint'] = total[:, 1:] / total[:, 1:].sum(axis=1, keepdims=True).clip(1e-12)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--local-compact', action='store_true')
    ap.add_argument('--tabicl', action='store_true')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--tabicl-only', action='store_true')
    mode.add_argument('--tri-only', action='store_true')
    mode.add_argument('--v7-only', action='store_true')
    mode.add_argument('--pump-control', action='store_true', help='Train the same pump heads with peer features disabled')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / 'configs/ml_config_v5_ultra.yaml')
    catalog = pd.read_csv(ROOT / 'data/assets.csv')
    train = merge_assets(pd.read_csv(ROOT / 'data/train.csv'), catalog, cfg)
    test = merge_assets(pd.read_csv(ROOT / 'data/test.csv'), catalog, cfg)
    schema = resolve_schema(train, cfg)
    folds = make_temporal_unseen_folds(train, schema, n_folds=4, embargo_days=7, unseen_fraction=.2, seed=42)
    if len(folds) != 4 or sum(len(f.val_idx) for f in folds) != 34800:
        raise RuntimeError('V9 requires the exact V8 validation geometry')

    def run(tr, va, name, seed):
        seed_everything(seed)
        path = args.out / (name + '.npz')
        if not path.is_file():
            print(f'Start {name}: {len(tr)} train / {len(va)} score rows', flush=True)
            checkpoint = str(ROOT / 'artifacts/pretrained/tabicl.ckpt') if args.tabicl or args.tabicl_only else None
            if args.v7_only:
                specialist = TransferTriFault.fit(tr, schema, tr.fault_7d.to_numpy(), seed=seed)
                pred = {'tri_v7_refit': specialist.predict(va, tr)}
            elif args.tri_only:
                pred = tri_partition(tr, va, schema, seed, checkpoint)
            else:
                pred = partition(tr, va, schema, cfg, seed, gpu=not args.local_compact, tabicl=checkpoint,
                                 local=args.local_compact or args.tabicl_only, pump_control=args.pump_control)
            if args.tabicl_only:
                pred = {key: value for key, value in pred.items() if 'tabicl' in key}
            temp = path.with_suffix('.tmp.npz')
            np.savez_compressed(temp, row_id=va.row_id.to_numpy(dtype=str), **pred)
            temp.replace(path)
        print(f'Completed {name}', flush=True)

    for fold in folds:
        run(train.iloc[fold.train_idx].reset_index(drop=True), train.iloc[fold.val_idx].reset_index(drop=True),
            f'fold_{fold.fold_id}', 42 + fold.fold_id)
    run(train, test, 'test', 2026)


if __name__ == '__main__':
    main()
