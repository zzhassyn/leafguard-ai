from __future__ import annotations

import json
import copy
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

LOGGER = logging.getLogger("leafguard")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_config(path: str | Path = "configs/ml_config.yaml", best_params_path: str | Path | None = None,
                apply_tuning_overlay: bool = True) -> dict[str, Any]:
    """Load local YAML inheritance, with an explicit allowlisted tuning overlay."""
    def merge(base, extra):
        result = copy.deepcopy(base)
        for key, value in extra.items():
            result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
        return result
    def read(current, seen):
        current = Path(current).resolve()
        if current in seen:
            raise ValueError('Configuration inheritance cycle.')
        with current.open(encoding='utf-8') as stream:
            cfg = yaml.safe_load(stream)
        if not isinstance(cfg, dict):
            raise ValueError('Configuration must be a YAML mapping.')
        parent = cfg.pop('extends', None)
        return merge(read(current.parent / parent, seen | {current}), cfg) if parent else cfg
    cfg = read(path, set())
    overlay = best_params_path or cfg.get('tuning', {}).get('best_params_path')
    if overlay and apply_tuning_overlay:
        with Path(overlay).open(encoding='utf-8') as stream:
            best = json.load(stream)
        params = best.get('models', {})
        if not params or set(params) - {'lgbm_params', 'catboost_params', 'xgb_params'} or not all(isinstance(v, dict) for v in params.values()):
            raise ValueError('Optuna overlay must contain only GBDT model parameter dictionaries.')
        cfg = merge(cfg, {'models': params})
        cfg.setdefault('tuning', {})['loaded_best_params_path'] = str(overlay)
    return cfg


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)
