"""Read-only safety checks for local and Brev ML configurations."""
from __future__ import annotations

from pathlib import Path


def validate_ml_config(cfg: dict) -> dict:
    features, models, val = (cfg.get(k, {}) for k in ('features', 'models', 'validation'))
    if features.get('include_workshop_feature') or features.get('include_asset_id_feature'):
        raise ValueError('asset_id/workshop must never be model features.')
    if int(val.get('embargo_days', 7)) < 7:
        raise ValueError('embargo_days must be at least 7.')
    if int(val.get('n_temporal_folds', 4)) < 2 or not 0 < float(val.get('unseen_asset_fraction', .2)) < 1:
        raise ValueError('At least two folds and a nonzero unseen-asset holdout are required.')
    if val.get('macro_f1_mode', 'fault_only') != 'fault_only' or float(models.get('risk_threshold', 0)) != 0:
        raise ValueError('Competition requires fault_only macro-F1 and risk_threshold = 0.0.')
    architectures = models.get('nn_architectures', ['tcn_gru_attention'])
    if not architectures or set(architectures) - {'tcn_gru_attention', 'transformer', 'multiscale_resnet'}:
        raise ValueError('Unknown NN architecture.')
    for key in ('gbdt_seeds', 'realmlp_seeds', 'nn_seeds'):
        seeds = models.get(key, [cfg.get('seed', 42)])
        if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or not all(isinstance(s, int) for s in seeds):
            raise ValueError(f'{key} must be a nonempty list of unique integer seeds.')
    if int(models.get('nn_seq_len', 21)) < 1 or int(models.get('realmlp_epochs', 24)) < 1:
        raise ValueError('Epochs and sequence length must be positive.')
    warnings = []
    if models.get('use_tabicl') and not Path(models.get('tabicl_model_path', 'missing')).is_file():
        warnings.append('TabICL checkpoint is not cached yet; setup_brev.sh prefetches it. Inference never downloads weights.')
    return {'valid': True, 'folds': int(val.get('n_temporal_folds', 4)),
            'embargo_days': int(val.get('embargo_days', 7)), 'architectures': architectures,
            'seed_counts': {k: len(models.get(k, [42])) for k in ('gbdt_seeds', 'realmlp_seeds', 'nn_seeds')},
            'warnings': warnings}
