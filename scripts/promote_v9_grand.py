"""Compare predeclared V9 blends, using only earlier folds to select weights."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss

from src.error_analysis import analyze_oof
from src.fault_specialist import blend_tri_faults
from src.models_gbdt import apply_fault_mask, physical_fault_mask
from src.postprocess import causal_ewm_risk
from src.schema import resolve_schema
from src.utils import load_config
from src.validation import evaluate_predictions, make_temporal_unseen_folds
from starter.validate import validate


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def average_precision(event, risk):
    return float(average_precision_score(event, risk)) if event.any() else 0.0


def metrics(y, risk, p, unseen, types, classes):
    predicted = np.asarray(classes)[p.argmax(axis=1)]
    result = evaluate_predictions(y, risk, predicted, classes, unseen_mask=unseen)
    event, pumps = y != 'healthy', types == 'pump'
    result.setdefault('ap_unseen', 0.0)
    result.setdefault('macro_f1_unseen', 0.0)
    result['pump_ap'] = average_precision(event[pumps], risk[pumps])
    result['brier'] = float(brier_score_loss(event, risk))
    result['fault_errors'] = int((event & (y != predicted)).sum())
    return result


def risk_metrics(event, risk, unseen, pump):
    return {'ap': average_precision(event, risk),
            'ap_unseen': average_precision(event[unseen], risk[unseen]),
            'pump_ap': average_precision(event[pump], risk[pump]),
            'brier': float(brier_score_loss(event, risk))}


def passes(base, candidate, strict=True):
    epsilon = 1e-12
    better = candidate['ap'] > base['ap'] + epsilon or candidate['macro_f1'] > base['macro_f1'] + epsilon
    return ((better or not strict) and all(candidate[k] >= base[k] - epsilon for k in
            ('ap_unseen', 'macro_f1_unseen', 'pump_ap')) and candidate['brier'] <= base['brier'] + epsilon)


def read_predictions(directory, frames):
    result = []
    for name, frame in frames:
        with np.load(directory / f'{name}.npz', allow_pickle=False) as data:
            if not np.array_equal(data['row_id'], frame.row_id.to_numpy(dtype=str)):
                raise ValueError(f'V9 row IDs do not match: {name}')
            result.append({k: data[k] for k in data.files if k != 'row_id'})
    families = set.intersection(*(set(r) for r in result))
    if not families:
        raise ValueError('V9 exports lack common families')
    return {key: np.concatenate([frame[key] for frame in result]) for key in sorted(families)}


def available_predictions(directory, frames):
    if directory is None:
        return {}
    result = read_predictions(directory, frames)
    if directory.name == 'primary':
        # Each optional stage must have every requested partition.
        for name in ('tabicl', 'tri_extra', 'v7_refit'):
            extra = directory.parent / name
            if all((extra / f'{fold}.npz').is_file() for fold, _ in frames):
                optional = read_predictions(extra, frames)
                if set(optional) & set(result):
                    raise ValueError('Duplicate optional V9 families')
                result.update(optional)
    return result


def historical_experts(artifacts, reference, *, test=False):
    """Read raw historical fold predictions with matching row metadata."""
    part = 'test' if test else 'oof'
    columns = ['row_id'] if test else ['row_id', 'fold', 'is_unseen', 'y_true']

    def aligned(folder):
        frame = pd.read_csv(artifacts / folder / f'{part}_predictions.csv')
        if not np.array_equal(frame[columns], reference[columns]):
            raise ValueError(f'V9 historical archive does not match {part}: {folder}')
        return frame

    out = {}
    for version, folder, keys in (
        ('v4', 'v4_max', ('risk__lgbm_prox', 'risk__tabicl_risk', 'fault__realmlp_cond')),
        ('v5', 'v5_ultra', ('risk__realmlp_prox', 'risk__tabm_prox', 'risk__bayes_14')),
    ):
        aligned(folder)
        with np.load(artifacts / folder / f'{part}_family_predictions.npz', allow_pickle=False) as data:
            for key in keys:
                task, name = key.split('__', 1)
                out[f'{task}_{version}_{name}'] = data[key]

    aligned('v6_grand')
    v6_name = f'{part}_v6_predictions.npz'
    # These trusted, locally generated legacy NPZs encode row IDs as object arrays.
    with np.load(artifacts / 'v6_spec' / v6_name, allow_pickle=not test) as data:
        if not test and not np.array_equal(data['row_id'], reference.row_id):
            raise ValueError('V6 specialist row IDs do not match')
        key = 'v6_tabicl_v5_full' if test else 'risk__v6_tabicl_v5_full'
        out['risk_v6_tabicl_full'] = data[key]
    with np.load(artifacts / 'v8_l4' / f'v8_l4_{part}.npz', allow_pickle=True) as data:
        if not np.array_equal(data['row_id'], reference.row_id):
            raise ValueError('V8 L4 row IDs do not match')
        for name in ('v8_global_xgb_aug', 'v8_global_realmlp', 'v8_tabicl_8cls_risk'):
            out['risk_' + name] = data[name]
        out['risk_pump_v8_hydraulic'] = data['v8_pump_gbdt_hyd']
        out['tri_peer_v8'] = data['v8_tri_gpu_proba']
    return out


def transforms(frame, expert, classes):
    base_risk = frame.risk_7d.to_numpy()
    base_p = frame[['p__' + c for c in classes]].to_numpy()
    kinds = frame.asset_type.to_numpy()
    folds = frame.fold.to_numpy() if 'fold' in frame else None
    mask = physical_fault_mask(classes)
    r = {'v8': base_risk}
    f = {'v8': base_p}
    tri = [classes.index(c) for c in ('winding_overheat', 'lubrication_loss', 'overload')]
    for offset in (-.08, .08):
        r[f'calibration_offset_{offset:+.2f}'] = expit(logit(base_risk.clip(1e-6, 1-1e-6)) + offset)
    types = ('pump', 'motor', 'fan', 'gearbox')
    risk_smoothing = {alpha: causal_ewm_risk(base_risk, frame, alpha, fold_ids=folds) for alpha in (.85, .95)}
    type_masks = {kind: kinds == kind for kind in types}
    for alphas in product((1., .95, .85), repeat=len(types)):
        active = [(kind, alpha) for kind, alpha in zip(types, alphas) if alpha < 1.]
        if not active:
            continue
        smooth = base_risk.copy()
        for kind, alpha in active:
            mask_kind = type_masks[kind]
            smooth[mask_kind] = risk_smoothing[alpha][mask_kind]
        name = '_'.join(f'{kind}_{alpha:.2f}' for kind, alpha in active)
        r['ewm_risk_' + name] = smooth
    for alpha in (.65, .75, .85):
        values = np.column_stack([causal_ewm_risk(base_p[:, j], frame, alpha, fold_ids=folds)
                                  for j in range(len(classes))])
        f[f'ewm_{alpha:.2f}'] = apply_fault_mask(values, kinds, mask)
        # Restrict smoothing to the physically confusable families while
        # retaining their original total mass and all other fault scores.
        tri_mass = base_p[:, tri].sum(axis=1, keepdims=True)
        normalized = values[:, tri] / values[:, tri].sum(axis=1, keepdims=True).clip(1e-12)
        scoped = base_p.copy()
        scoped[:, tri] = np.where(tri_mass > 0, normalized * tri_mass, base_p[:, tri])
        f[f'ewm_tri_{alpha:.2f}'] = apply_fault_mask(scoped, kinds, mask)
    expert = {name: np.where(kinds == 'pump', pred, base_risk)
              if name.startswith('risk_pump_') and pred.shape == base_risk.shape else pred
              for name, pred in expert.items()}
    for name, pred in expert.items():
        if len(pred) != len(frame) or not np.isfinite(pred).all():
            raise ValueError(f'Invalid V9 probabilities: {name}')
    # Keep the share of a model family independent of its number of exported heads.
    ensemble = {}
    for name, keys in {
        'hazard': ('risk_tail_lgb', 'risk_hazard_7'),
        'temporal': tuple(key for key in expert if key.startswith('risk_nn_')),
        'tabicl': ('risk_tabicl_binary', 'risk_tabicl_joint'),
    }.items():
        if keys and all(key in expert for key in keys):
            ensemble[name] = np.mean([logit(expert[key].clip(1e-6, 1-1e-6)) for key in keys], axis=0)
    pools = {}
    if {'hazard', 'temporal'} <= ensemble.keys():
        pools['risk_pool_hazard_temporal'] = expit((ensemble['hazard'] + ensemble['temporal']) / 2)
    if len(ensemble) == 3:
        pools['risk_pool_hazard_temporal_tabicl'] = expit(np.mean(list(ensemble.values()), axis=0))
    if 'risk_v4_lgbm_prox' in expert:
        legacy_groups = (('risk_v4_lgbm_prox', 'risk_v8_global_xgb_aug'),
                         ('risk_v5_realmlp_prox', 'risk_v5_tabm_prox'),
                         ('risk_v4_tabicl_risk', 'risk_v6_tabicl_full', 'risk_v8_tabicl_8cls_risk'))
        legacy = [np.mean([logit(expert[key].clip(1e-6, 1-1e-6)) for key in keys], axis=0) for keys in legacy_groups]
        pools['risk_pool_historical'] = expit(np.mean(legacy, axis=0))
        if ensemble:
            pools['risk_pool_historical_plus_v9'] = expit((np.mean(legacy, axis=0) + np.mean(list(ensemble.values()), axis=0)) / 2)
    for name, pred in {**expert, **pools}.items():
        if name.startswith('risk_') and pred.ndim == 1:
            for weight in (.025, .075, .15):
                blended = expit((1-weight) * logit(base_risk.clip(1e-6, 1-1e-6)) + weight * logit(pred.clip(1e-6, 1-1e-6)))
                r[f'{name}_{weight}'] = np.where(kinds == 'pump', blended, base_risk) if name.startswith('risk_pump_') else blended
        elif name.startswith('tri_') and pred.shape == (len(frame), len(tri)):
            refined = blend_tri_faults(base_p, pred, classes)
            for w in (.1, .25, .5):
                f[f'{name}_{w}'] = apply_fault_mask((1-w)*base_p + w*refined, kinds, mask)
        elif name.startswith('fault_') and pred.shape == base_p.shape:
            for w in (.05, .15):
                f[f'{name}_{w}'] = apply_fault_mask((1-w)*base_p + w*pred, kinds, mask)
    return r, f


def forward_select(frame, risk_options, fault_options, classes):
    folds, y = frame.fold.to_numpy(), frame.y_true.to_numpy()
    un, kinds = frame.is_unseen.to_numpy(), frame.asset_type.to_numpy()
    r, p = risk_options['v8'].copy(), fault_options['v8'].copy()

    def choose(mask):
        if not mask.any():
            return 'v8', 'v8'
        def score(a, b):
            return metrics(y[mask], risk_options[a][mask], fault_options[b][mask], un[mask], kinds[mask], classes)
        base = score('v8', 'v8')
        chosen_r, chosen_f = 'v8', 'v8'
        best_r, top_f1 = (base['ap'], -base['brier']), base['macro_f1']
        for name in risk_options:
            m = {**base, **risk_metrics(y[mask] != 'healthy', risk_options[name][mask], un[mask], kinds[mask] == 'pump')}
            candidate_r = (m['ap'], -m['brier'])
            if candidate_r > best_r and passes(base, m, strict=False):
                chosen_r, best_r = name, candidate_r
        for name in fault_options:
            m = score('v8', name)
            if m['macro_f1'] > top_f1 and passes(base, m):
                chosen_f, top_f1 = name, m['macro_f1']
        return chosen_r, chosen_f

    audit = []
    dates = pd.to_datetime(frame.date)
    for fold in np.unique(folds):
        held = folds == fold
        earlier = (folds < fold) & (dates < dates[held].min() - pd.Timedelta(days=7)).to_numpy()
        a, b = choose(earlier)
        r[held], p[held] = risk_options[a][held], fault_options[b][held]
        base = metrics(y[held], risk_options['v8'][held], fault_options['v8'][held], un[held], kinds[held], classes)
        selected = metrics(y[held], r[held], p[held], un[held], kinds[held], classes)
        audit.append({'fold': int(fold), 'risk': a, 'fault': b, 'selection_rows': int(earlier.sum()),
                      'ap_v8': base['ap'], 'ap_v9': selected['ap'], 'fault_errors_v8': base['fault_errors'],
                      'fault_errors_v9': selected['fault_errors']})
    return r, p, audit, choose(np.ones(len(frame), dtype=bool))


def evaluate(families, report_dir=None, *, include_legacy=False):
    art = ROOT / 'artifacts'
    stage = Path(report_dir) if report_dir else ROOT / '.cache/v9/candidate'
    archive = art / 'v8_grand'
    base = archive if (archive / 'cv_summary.json').is_file() else art
    summary = json.loads((base / 'cv_summary.json').read_text(encoding='utf-8'))
    if not summary['oof_protocol'].endswith('v8_grand'):
        raise ValueError('Expected V8 baseline artifacts')
    cfg = load_config(ROOT / 'configs/ml_config.yaml')
    train = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    schema = resolve_schema(train, cfg)
    classes = schema.fault_classes
    folds = make_temporal_unseen_folds(train, schema, n_folds=4, embargo_days=7, unseen_fraction=.2, seed=42)
    frames = [(f'fold_{f.fold_id}', train.iloc[f.val_idx]) for f in folds]
    baseline = pd.read_csv(base / 'oof_predictions.csv')
    meta = pd.concat([frame for _, frame in frames], ignore_index=True)
    if (not np.array_equal(meta.row_id, baseline.row_id) or not np.array_equal(meta.fault_7d, baseline.y_true)
            or not np.array_equal(np.concatenate([f.val_is_unseen for f in folds]), baseline.is_unseen)
            or not np.array_equal(np.concatenate([np.full(len(f.val_idx), f.fold_id) for f in folds]), baseline.fold)
            or len(meta) != 34800 or baseline.y_true.ne('healthy').sum() != 844):
        raise ValueError('V8 OOF does not match the frozen folds')
    cols = ['asset_id', 'asset_type', 'date', 'days_since_repair']
    baseline = pd.concat([baseline, meta[cols]], axis=1)
    experts = available_predictions(families, frames)
    if include_legacy:
        experts.update(historical_experts(art, baseline))
    options_r, options_p = transforms(baseline, experts, classes)
    risk, p, audit, deployment = forward_select(baseline, options_r, options_p, classes)
    def score(r, p):
        return metrics(baseline.y_true.to_numpy(), r, p, baseline.is_unseen.to_numpy(), baseline.asset_type.to_numpy(), classes)
    original = score(options_r['v8'], options_p['v8'])
    candidate = score(risk, p)
    decision = {'baseline': original, 'candidate': candidate, 'outer_selection': audit, 'deployment': list(deployment),
                'accepted_oof': passes(original, candidate),
                'families': sorted(experts),
                'fixed_diagnostics': {'risk': {k: risk_metrics(baseline.y_true.ne('healthy').to_numpy(), v,
                                                               baseline.is_unseen.to_numpy(), baseline.asset_type.eq('pump').to_numpy())
                                              for k, v in options_r.items()},
                                      'fault': {k: score(options_r['v8'], v) for k, v in options_p.items()}}}
    stage.mkdir(parents=True, exist_ok=True)
    (stage / 'gate.json').write_text(json.dumps(decision, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in decision.items() if k != 'fixed_diagnostics'}, indent=2))
    return decision, (art, stage, archive, base, summary, test, classes, cols, baseline, risk, p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--families', type=Path)
    parser.add_argument('--legacy', action='store_true', help='Include aligned historical expert predictions')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    decision, state = evaluate(args.families, include_legacy=args.legacy)
    if not args.apply or not decision['accepted_oof']:
        return
    art, stage, archive, base, summary, test, classes, cols, baseline, risk, p = state
    candidate, audit, deployment = decision['candidate'], decision['outer_selection'], decision['deployment']
    test_pred = pd.read_csv(base / 'test_predictions.csv')
    submission_path = ROOT / 'predictions.csv'
    original_file = ROOT / '.cache/v8_backup/predictions.csv'
    if not np.array_equal(test_pred.row_id, test.row_id) or digest(submission_path) != digest(original_file):
        raise ValueError('Official baseline has changed or test IDs are misaligned')
    test_pred = pd.concat([test_pred, test[cols]], axis=1)
    expert_test = available_predictions(args.families, [('test', test)])
    if args.legacy:
        expert_test.update(historical_experts(art, test_pred, test=True))
    tr, tf = transforms(test_pred, expert_test, classes)
    if deployment[0] not in tr or deployment[1] not in tf:
        raise ValueError('Selected V9 experts are missing from the test exports')
    rr, ff = tr[deployment[0]], tf[deployment[1]]
    if not np.isfinite(rr).all() or not np.isfinite(ff).all() or not .018 <= rr.mean() <= .020:
        raise ValueError('V9 test mean fails calibration gate')
    submission = pd.DataFrame({'row_id': test.row_id, 'risk_7d': rr.round(6),
                               'fault_type': np.asarray(classes)[ff.argmax(axis=1)]})
    submission.to_csv(stage / 'predictions.csv', index=False)
    validate(stage / 'predictions.csv', ROOT / 'data/test.csv')
    oof = baseline[['row_id', 'fold', 'is_unseen', 'y_true']].assign(risk_7d=risk, fault_type=np.asarray(classes)[p.argmax(axis=1)])
    exported = submission.copy()
    ui = pd.read_parquet(base / 'ui_bundle.parquet')
    if not np.array_equal(ui.row_id, test.row_id):
        raise ValueError('UI IDs do not match test')
    ui['risk_7d'], ui['fault_type'], ui['raw_fault_type'] = rr, submission.fault_type, submission.fault_type
    ui['display_fault_type'] = np.where(rr >= .30, submission.fault_type, 'healthy')
    for j, label in enumerate(classes):
        oof['p__' + label], exported['p__' + label], ui['prob__' + label] = p[:, j], ff[:, j], ff[:, j]
    oof.to_csv(stage / 'oof_predictions.csv', index=False)
    exported.to_csv(stage / 'test_predictions.csv', index=False)
    ui.to_parquet(stage / 'ui_bundle.parquet', index=False)
    analysis = analyze_oof(oof, classes, 'healthy', 'fault_only')
    summary.update(oof_protocol='forward_cross_fitted_4fold_v9_grand', oof_metrics=candidate, error_analysis=analysis,
                   v9_audit={'outer_selection': audit, 'deployment': list(deployment), 'test_mean_risk': float(rr.mean()),
                             'fault_errors': candidate['fault_errors'], 'v8_oof_sha256': digest(base / 'oof_predictions.csv')})
    for file, obj in [('cv_summary.json', summary), ('error_analysis.json', analysis)]:
        (stage / file).write_text(json.dumps(obj, indent=2), encoding='utf-8')
    archive.mkdir(exist_ok=True)
    shutil.copy2(original_file, archive / 'predictions.csv')
    for name in ('oof_predictions.csv', 'test_predictions.csv', 'ui_bundle.parquet', 'cv_summary.json', 'error_analysis.json'):
        destination = art / name
        if not (archive / name).exists():
            shutil.copy2(destination, archive / name)
        temp = destination.with_suffix(destination.suffix + '.tmp')
        shutil.copy2(stage / name, temp)
        temp.replace(destination)
    temp = ROOT / '.cache/v9/final.csv'
    shutil.copy2(stage / 'predictions.csv', temp)
    temp.replace(submission_path)
    print('Promoted V9 after official validation.')


if __name__ == '__main__':
    main()
