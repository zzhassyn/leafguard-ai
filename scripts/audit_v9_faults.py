"""Summarize V8 classification errors and export private diagnostic rows."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.peer_features import build_peer_features
from src.schema import resolve_schema
from src.utils import load_config


def main():
    out = ROOT / '.cache/v9'
    archive = ROOT / 'artifacts/v8_grand/oof_predictions.csv'
    oof = pd.read_csv(archive if archive.is_file() else ROOT / 'artifacts/oof_predictions.csv')
    source = pd.read_csv(ROOT / 'data/train.csv')
    schema = resolve_schema(source, load_config(ROOT / 'configs/ml_config.yaml'))
    rows = source.set_index('row_id').loc[oof.row_id].reset_index()
    peers = pd.concat([build_peer_features(rows.loc[oof.fold == fold], schema)
                       for fold in sorted(oof.fold.unique())]).sort_index()
    data = pd.concat([rows, oof.drop(columns='row_id'), peers], axis=1)
    wrong = data.loc[data.y_true.ne('healthy') & data.y_true.ne(data.fault_type)].copy()
    wrong.to_csv(out / 'v8_errors_private.csv', index=False)
    summary = wrong.groupby(['asset_type', 'y_true', 'fault_type', 'is_unseen']).size().rename('count').reset_index()
    print(json.dumps(summary.to_dict('records'), indent=2))


if __name__ == '__main__':
    main()
