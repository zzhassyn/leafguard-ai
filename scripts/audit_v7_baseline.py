"""Validate exact V6 fold membership and export private ranked diagnostic rows."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.schema import merge_assets, resolve_schema
from src.utils import load_config
from src.validation import evaluate_predictions, make_temporal_unseen_folds


def load_baseline(root: Path):
    cfg = load_config(root / 'configs/ml_config.yaml')
    train = merge_assets(pd.read_csv(root / 'data/train.csv'), pd.read_csv(root / 'data/assets.csv'), cfg)
    schema = resolve_schema(train, cfg)
    folds = make_temporal_unseen_folds(train, schema, n_folds=4, embargo_days=7, unseen_fraction=.2, seed=42)
    archived = root / 'artifacts/v6_grand/oof_predictions.csv'
    source = archived if archived.is_file() else root / 'artifacts/oof_predictions.csv'
    oof = pd.read_csv(source).set_index('row_id')
    if not oof.index.is_unique:
        raise ValueError('Duplicate V6 OOF row IDs')
    expected = train.iloc[np.concatenate([f.val_idx for f in folds])].copy().reset_index(drop=True)
    if set(oof.index) != set(expected.row_id) or len(expected) != 34800:
        raise ValueError('V6 row coverage differs from the required four folds')
    aligned = oof.loc[expected.row_id].reset_index()
    checks = (
        np.array_equal(aligned.fold, np.concatenate([np.full(len(f.val_idx), f.fold_id) for f in folds])),
        np.array_equal(aligned.is_unseen, np.concatenate([f.val_is_unseen for f in folds])),
        np.array_equal(aligned.y_true, expected.fault_7d),
        aligned.y_true.ne('healthy').sum() == 844,
    )
    if not all(checks):
        raise ValueError('V6 labels, fold IDs or unseen flags do not match')
    return train, schema, folds, expected.merge(aligned, on='row_id', validate='one_to_one', sort=False)


def main():
    _, schema, _, data = load_baseline(ROOT)
    out = ROOT / '.cache/v7'
    out.mkdir(parents=True, exist_ok=True)
    positive = data.y_true.ne('healthy')
    fault = data.loc[positive & data.y_true.ne(data.fault_type)].copy()
    fault.to_csv(out / 'v6_fault_errors_private.csv', index=False)
    summary = evaluate_predictions(data.y_true, data.risk_7d, data.fault_type, schema.fault_classes,
                                   unseen_mask=data.is_unseen.to_numpy())
    summary['fault_confusions'] = [{**row, 'count': int(row['count'])} for row in
                                  fault.groupby(['y_true', 'fault_type']).size().rename('count').reset_index().to_dict('records')]
    summary['slices'] = {}
    for key, mask in [('pump', data.asset_type.eq('pump')), ('unseen', data.is_unseen)]:
        group = data.loc[mask]
        group_positive = positive.loc[mask]
        summary['slices'][key] = evaluate_predictions(group.y_true, group.risk_7d, group.fault_type, schema.fault_classes)
        for tag, rows, ascending in [('fn', group[group_positive], True), ('fp', group[~group_positive], False)]:
            rank = rows.sort_values(['risk_7d', 'row_id'], ascending=[ascending, True]).head(50)
            rank.to_csv(out / f'v6_{key}_{tag}_private.csv', index=False)
            summary['slices'][key][f'{tag}_risk_range'] = [float(rank.risk_7d.min()), float(rank.risk_7d.max())]
            summary['slices'][key][f'{tag}_fault_counts'] = rank.y_true.value_counts().to_dict() if tag == 'fn' else rank.fault_type.value_counts().to_dict()
    (out / 'baseline_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
