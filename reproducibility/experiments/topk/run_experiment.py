"""Chronological Top-K candidate-set pilot with explicit delayed feedback."""
import argparse
from collections import deque
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
import time

import numpy as np

from audit_data import ROOT, load_market

HERE = Path(__file__).resolve().parent


def top_indices(values, k):
    # Stable asset-index tie break, used consistently for predictions and outcomes.
    return np.argsort(-np.asarray(values), kind='stable')[:k]


def conformal_quantile(scores, alpha):
    """Finite-sample order statistic, infinity when calibration is insufficient."""
    values = np.asarray(scores, dtype=float)
    if len(values) == 0:
        return float('inf')
    j = int(math.ceil((len(values) + 1) * (1-alpha)))
    if j > len(values):
        return float('inf')
    return float(np.partition(values, j-1)[j-1])


def calibration_scores(pred, truth, k, scale):
    real_top = top_indices(truth, k)
    rank = np.empty(len(pred), dtype=int)
    rank[top_indices(pred, len(pred))] = np.arange(1, len(pred)+1)
    threshold = pred[top_indices(pred, k)[-1]]
    gap = max(0.0, float(threshold - np.min(pred[real_top])))
    return float(rank[real_top].max()/len(pred)), gap, gap/scale


def candidate_mask(pred, k, score, mode, scale=1):
    result = np.zeros(len(pred), dtype=bool)
    if mode == 'rank':
        m = len(pred) if not np.isfinite(score) else min(len(pred), max(k, int(np.ceil(score*len(pred)-1e-12))))
        result[top_indices(pred, m)] = True
    else:
        threshold = pred[top_indices(pred, k)[-1]] - score*scale
        result = pred >= threshold
    return result


def features(prices, valid, lookback=20):
    """Causal, within-asset ratios; invariant to constant full-series scaling."""
    total, n = prices.shape
    x = np.full((total, n, 14), np.nan)
    eligible = np.zeros((total, n), dtype=bool)
    scale = np.full(total, np.nan)
    for t in range(lookback, total):
        window = prices[t-lookback:t+1]
        good = valid[t-lookback:t+1].all(axis=0)
        returns = window[1:]/window[:-1]-1
        cols = [returns[-1-j] for j in range(5)]
        cols += [prices[t]/prices[t-lag]-1 for lag in (5, 10, 20)]
        cols += [returns[-5:].std(axis=0), returns.std(axis=0)]
        cols += [prices[t]/window[-5:].mean(axis=0)-1,
                 prices[t]/window[-20:].mean(axis=0)-1]
        for col in (cols[5], cols[7]):
            ranks = np.zeros(n)
            ids = np.flatnonzero(good)
            if len(ids):
                ranks[ids[top_indices(col[ids], len(ids))]] = np.linspace(1, 0, len(ids))
            cols.append(ranks)
        x[t] = np.column_stack(cols)
        eligible[t] = good & np.isfinite(x[t]).all(axis=1)
        if eligible[t].any():
            scale[t] = max(1e-8, float(np.sqrt(np.mean(returns[:, eligible[t]]**2))))
    return x, eligible, scale


def block_resample_indices(n, block, rng):
    starts = rng.integers(0, n, size=math.ceil(n/block))
    return ((starts[:, None]+np.arange(block)) % n).ravel()[:n]


def fit_forecaster(x, y, origins, name, config):
    if name == 'momentum20':
        return x[:, :, 7]*config['active_horizon']/20, None
    train_x, train_y = x[origins], y[origins]
    if not np.isfinite(train_x).all() or not np.isfinite(train_y).all():
        raise ValueError('Training universe must have complete features/labels')
    flat = train_x.reshape(-1, train_x.shape[-1])
    mu, sigma = flat.mean(axis=0), flat.std(axis=0)
    sigma = np.maximum(sigma, 1e-8)
    # Center target cross-sectionally: a common daily offset does not affect Top-K.
    centered_y = train_y-train_y.mean(axis=1, keepdims=True)
    z = np.concatenate([np.ones((*train_x.shape[:2], 1)), (train_x-mu)/sigma], axis=2)
    xtx = np.einsum('dni,dnj->dij', z, z, optimize=True)
    xty = np.einsum('dni,dn->di', z, centered_y, optimize=True)
    penalty = np.eye(z.shape[-1])*config['ridge_penalty']
    penalty[0, 0] = 0
    denom = train_y.size
    beta = np.linalg.solve(xtx.sum(axis=0)/denom+penalty, xty.sum(axis=0)/denom)
    all_z = np.concatenate([np.ones((*x.shape[:2], 1)), (x-mu)/sigma], axis=2)
    pred = all_z@beta
    boot_betas = {}
    for seed in config['bootstrap_seeds']:
        rng = np.random.default_rng(seed)
        betas = []
        for _ in range(config['bootstrap_members']):
            ids = block_resample_indices(len(origins), config['bootstrap_day_block'], rng)
            betas.append(np.linalg.solve(xtx[ids].sum(axis=0)/denom+penalty,
                                        xty[ids].sum(axis=0)/denom))
        boot_betas[seed] = np.asarray(betas)
    return pred, (all_z, boot_betas)


def set_metrics(mask, truth, k):
    actual = top_indices(truth, k)
    hits = int(mask[actual].sum())
    m = int(mask.sum())
    return {'set_size': m, 'size_fraction': m/len(truth),
            'miss_fraction': 1-hits/k, 'false_inclusion_fraction': 1-hits/m if m else 0.0,
            'all_topk_covered': int(hits == k), 'hits': hits}


def rank_ic(pred, truth):
    rp, ry = np.empty(len(pred)), np.empty(len(truth))
    rp[top_indices(pred, len(pred))] = np.arange(len(pred))
    ry[top_indices(truth, len(truth))] = np.arange(len(truth))
    return float(np.corrcoef(rp, ry)[0, 1])


def run_case(market, horizon, model_name, config, output):
    start = time.time()
    prices, valid, (train_end, test_start), audit = load_market(market)
    # Universe determined BEFORE calibration/test, never by future survivorship.
    core = valid[:train_end].all(axis=0)
    asset_ids = np.flatnonzero(core)
    prices, valid = prices[:, core], valid[:, core]
    x, eligible, scale = features(prices, valid, config['lookback'])
    scale *= np.sqrt(horizon)
    y = np.full(prices.shape, np.nan)
    y[:-horizon] = prices[horizon:]/prices[:-horizon]-1
    y[:-horizon][~valid[horizon:]] = np.nan
    origins = np.arange(config['lookback'], train_end-horizon)
    assert (origins+horizon < train_end).all()
    case_config = dict(config, active_horizon=horizon)
    pred, bootstrap = fit_forecaster(x, y, origins, model_name, case_config)
    histories = {k: deque(maxlen=config['calibration_window']) for k in config['top_k']}
    residual_pool = deque(maxlen=config['calibration_window'])
    # Initial residual pool contains only labels already known before calibration.
    for t in origins:
        residual_pool.append((t+horizon, y[t]-pred[t]))
    pending = deque()
    rngs = {seed: np.random.default_rng(seed+10000*horizon) for seed in config['bootstrap_seeds']}
    rows, metrics, prediction_days = [], [], []
    saved_origins, saved_predictions, saved_truths, saved_eligibility = [], [], [], []
    skipped_missing, skipped_calibration, scored_days = 0, 0, 0

    for t in range(train_end, len(prices)-horizon):
        # Mature feedback FIRST. No target from origin t is inspected until sets exist.
        while pending and pending[0][0]+horizon <= t:
            old, ids, old_pred, old_scale = pending.popleft()
            assert old+horizon <= t
            old_y = y[old, ids]
            if np.isfinite(old_y).all():
                for k in histories:
                    if len(ids) >= k:
                        histories[k].append((old+horizon, calibration_scores(old_pred, old_y, k, old_scale)))
            if np.isfinite(y[old]).all() and np.isfinite(pred[old]).all():
                residual_pool.append((old+horizon, y[old]-pred[old]))
        ids = np.flatnonzero(eligible[t])
        if len(ids) < max(config['top_k']):
            continue
        point = pred[t, ids]
        pending.append((t, ids.copy(), point.copy(), scale[t]))
        if t < test_start:
            continue
        saved_origins.append(t)
        saved_predictions.append(pred[t].copy())
        saved_truths.append(y[t].copy())
        saved_eligibility.append(eligible[t].copy())
        if min(len(v) for v in histories.values()) < config['minimum_calibration_days']:
            skipped_calibration += 1
            continue
        last_maturity = max(v[-1][0] for v in histories.values())
        assert last_maturity <= t
        samples = [r for matured, r in residual_pool if matured <= t and np.isfinite(r[ids]).all()]
        if not samples:
            raise ValueError('No matured joint residuals available')
        sets = []
        for k in config['top_k']:
            for fraction in config['prefix_fractions']:
                m = min(len(ids), max(k, int(math.ceil(len(ids)*fraction))))
                mask = np.zeros(len(ids), dtype=bool)
                mask[top_indices(point, m)] = True
                sets.append((k, 'point_prefix', f'fraction={fraction:g}', -1, mask))
            scores = np.array([value for _, value in histories[k]])
            for alpha in config['alpha_grid']:
                for mode, column, multiplier in [('rank', 0, 1), ('gap', 1, 1), ('scaled_gap', 2, scale[t])]:
                    q = conformal_quantile(scores[:, column], alpha)
                    mask = candidate_mask(point, k, q, 'rank' if mode == 'rank' else 'gap', multiplier)
                    sets.append((k, f'rolling_{mode}', f'alpha={alpha:g}', -1, mask))
        for seed, rng in rngs.items():
            b = config['bootstrap_members']
            if bootstrap is None:
                draws = np.tile(point, (b, 1))
            else:
                all_z, betas = bootstrap
                draws = betas[seed]@all_z[t, ids].T
            residual_ids = rng.integers(0, len(samples), size=b)
            # Resample entire historical stock vectors; do not assume independent assets.
            draws += np.stack([samples[j][ids] for j in residual_ids])
            for k in config['top_k']:
                counts = np.zeros(len(ids))
                for sample in draws:
                    counts[top_indices(sample, k)] += 1
                probabilities = counts/b
                for cutoff in config['bootstrap_probability_grid']:
                    sets.append((k, 'bootstrap_predictive', f'p={cutoff:g}', seed, probabilities >= cutoff))

        # Future labels are accessed here solely for retrospective scoring.
        truth = y[t, ids]
        available = bool(np.isfinite(truth).all())
        prediction_days.append({'market': market, 'horizon': horizon, 'forecaster': model_name,
                                'origin': t, 'maturity': t+horizon, 'eligible_assets': len(ids),
                                'label_complete': int(available), 'calibration_days': len(histories[config['top_k'][0]]),
                                'latest_calibration_maturity': last_maturity})
        for k, method, setting, seed, mask in sets:
            common = {'market': market, 'horizon': horizon, 'forecaster': model_name,
                      'top_k': k, 'method': method, 'setting': setting, 'seed': seed,
                      'origin': t, 'eligible_assets': len(ids), 'label_complete': int(available),
                      'calibration_days': len(histories[k]), 'latest_calibration_maturity': last_maturity}
            if not available:
                rows.append({**common, 'set_size': int(mask.sum()), 'size_fraction': float(mask.mean()),
                             'miss_fraction': '', 'false_inclusion_fraction': '', 'all_topk_covered': '', 'hits': ''})
            else:
                rows.append({**common, **set_metrics(mask, truth, k)})
        if not available:
            skipped_missing += 1
        else:
            scored_days += 1
            metrics.append({'market': market, 'horizon': horizon, 'forecaster': model_name,
                            'origin': t, 'rank_ic': rank_ic(point, truth),
                            'mse': float(np.mean((point-(truth-truth.mean()))**2))})

    suffix = f'{market}_h{horizon}_{model_name}'
    np.savez_compressed(output/f'predictions_{suffix}.npz', origins=np.array(saved_origins),
                        predictions=np.array(saved_predictions), realized_returns=np.array(saved_truths),
                        eligibility=np.array(saved_eligibility), asset_source_indices=asset_ids)
    run_audit = {**audit, 'horizon': horizon, 'forecaster': model_name,
                 'training_complete_assets': int(core.sum()), 'train_label_latest': int(origins[-1]+horizon),
                 'first_calibration_origin': train_end, 'test_origin_start': test_start,
                 'scored_days': scored_days, 'excluded_incomplete_future_label_days': skipped_missing,
                 'excluded_insufficient_calibration_days': skipped_calibration,
                 'missing_label_policy': 'Prediction sets generated before retrospective exclusions; exclusions can bias representativeness.',
                 'elapsed_seconds': round(time.time()-start, 2)}
    print(json.dumps(run_audit), flush=True)
    return rows, metrics, prediction_days, run_audit


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, config):
    groups = {}
    keys = ['market', 'horizon', 'forecaster', 'top_k', 'method', 'setting', 'seed']
    for row in rows:
        if not row['label_complete']:
            continue
        key = tuple(row[x] for x in keys)
        groups.setdefault(key, []).append(row)
    result, rolling = [], []
    for key, values in groups.items():
        common = dict(zip(keys, key))
        row = {**common, 'days': len(values)}
        fields = ['set_size', 'size_fraction', 'miss_fraction', 'false_inclusion_fraction', 'all_topk_covered']
        for field in fields:
            row['mean_'+field] = float(np.mean([v[field] for v in values]))
        row['mean_eligible_assets'] = float(np.mean([v['eligible_assets'] for v in values]))
        # Random-set reference with equal size, not a guarantee or another trained model.
        row['random_expected_miss_at_actual_sizes'] = float(np.mean([1-v['size_fraction'] for v in values]))
        row['miss_improvement_over_random'] = row['random_expected_miss_at_actual_sizes']-row['mean_miss_fraction']
        vals = np.array([[v['miss_fraction'], v['size_fraction'], v['all_topk_covered']] for v in values])
        rng = np.random.default_rng(98765)
        draws = np.array([vals[block_resample_indices(len(vals), config['confidence_interval_block_days'], rng)].mean(axis=0)
                          for _ in range(config['confidence_interval_replicates'])])
        for i, name in enumerate(['miss', 'size_fraction', 'coverage']):
            row[name+'_ci_low'], row[name+'_ci_high'] = map(float, np.quantile(draws[:, i], [.025, .975]))
        result.append(row)
        first = min(v['origin'] for v in values)
        blocks = {}
        for v in values:
            block = (v['origin']-first)//config['report_block_days']
            blocks.setdefault(block, []).append(v)
        for block, subset in blocks.items():
            rolling.append({**common, 'block': block, 'days': len(subset),
                            'origin_start': min(v['origin'] for v in subset), 'origin_end': max(v['origin'] for v in subset),
                            **{'mean_'+f: float(np.mean([v[f] for v in subset])) for f in fields}})
    return result, rolling


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', default=str(HERE/'protocol.json'))
    args = parser.parse_args()
    protocol_path = Path(args.protocol)
    config = json.loads(protocol_path.read_text(encoding='utf8'))
    output = HERE/'results'
    output.mkdir(parents=True, exist_ok=True)
    snapshot = {'config': config, 'protocol_sha256': hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                'python': platform.python_version(), 'numpy': np.__version__,
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (output/'run_manifest.json').write_text(json.dumps(snapshot, indent=2), encoding='utf8')
    all_rows, all_metrics, all_prediction_days, audits = [], [], [], []
    for market in config['markets']:
        for horizon in config['horizons']:
            for model in config['forecasters']:
                rows, metrics, days, audit = run_case(market, horizon, model, config, output)
                all_rows.extend(rows)
                all_metrics.extend(metrics)
                all_prediction_days.extend(days)
                audits.append(audit)
                write_csv(output/f'daily_sets_{market}_h{horizon}_{model}.csv', rows)
    summary, rolling = summarize(all_rows, config)
    write_csv(output/'summary.csv', summary)
    write_csv(output/'rolling_blocks.csv', rolling)
    write_csv(output/'forecaster_daily.csv', all_metrics)
    write_csv(output/'prediction_days.csv', all_prediction_days)
    (output/'run_audits.json').write_text(json.dumps(audits, indent=2), encoding='utf8')
    print(f'Finished: {len(summary)} summary rows, {len(all_rows)} daily set rows.', flush=True)


if __name__ == '__main__':
    main()
