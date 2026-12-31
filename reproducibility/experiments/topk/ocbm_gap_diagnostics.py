"""Diagnose winner recurrence, decoder disagreement, and the financial scale assumptions."""
import argparse
import csv
import json
import math
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from audit_data import load_market
from run_experiment import features, top_indices


HERE = Path(__file__).resolve().parent
SEEDS = (1729, 2026, 31415, 2718, 57721)
MARKETS = ("NASDAQ", "SP500")
DATASETS = ("electricity", "traffic")


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def count_recurrence(sets):
    """Count pairs of dates sharing a winner pair, and pairs with identical targets."""
    item_pairs = Counter(pair for s in sets for pair in combinations(sorted(s), 2))
    full_sets = Counter(tuple(sorted(s)) for s in sets)
    return tuple(sum(math.comb(n, 2) for n in c.values()) for c in (item_pairs, full_sets))


def recurrence(dataset, targets, eligibility, block_rows, block_length=64, replicates=64):
    rng = random.Random(60917 + (0 if block_length == 64 else block_length))
    total_observed = np.zeros(2, dtype=int)
    total_null = np.zeros((replicates, 2), dtype=int)
    date_pairs = 0
    for block, start in enumerate(range(0, len(targets), block_length), 1):
        observed_sets = targets[start:start + block_length]
        eligible = eligibility[start:start + block_length]
        observed = count_recurrence(observed_sets)
        n = len(observed_sets)
        assert n >= 2
        shuffled = [set(target) for target in observed_sets]
        expected_degrees = Counter(i for s in shuffled for i in s)
        null = []
        accepted = 0
        # The proposal is reversible: each row has equal size and a valid swap
        # preserves the two row-difference sizes. Invalid proposals are self-loops.
        for replicate in range(replicates):
            proposals = (100 if replicate == 0 else 25) * n
            for _ in range(proposals):
                i, j = rng.sample(range(n), 2)
                only_i = sorted(shuffled[i] - shuffled[j])
                only_j = sorted(shuffled[j] - shuffled[i])
                if not only_i:
                    continue
                a, b = rng.choice(only_i), rng.choice(only_j)
                if eligible[i, b] and eligible[j, a]:
                    shuffled[i].remove(a)
                    shuffled[i].add(b)
                    shuffled[j].remove(b)
                    shuffled[j].add(a)
                    accepted += 1
            assert all(len(s) == len(observed_sets[0]) and all(eligible[i, a] for a in s)
                       for i, s in enumerate(shuffled))
            assert Counter(a for s in shuffled for a in s) == expected_degrees
            null.append(count_recurrence(shuffled))
        total_observed += observed
        total_null += null
        date_pairs += math.comb(n, 2)
        block_rows.append(dict(dataset=dataset, block_length=block_length, replicates=replicates, block=block, origins=n,
                               date_pairs=math.comb(n, 2), observed_pair_recurrence=observed[0],
                               reference_pair_recurrence=float(np.mean(np.array(null)[:, 0])),
                               observed_identical=observed[1], reference_identical=float(np.mean(np.array(null)[:, 1])),
                               accepted_swaps=accepted))
    return dict(blocks=block, date_pairs=date_pairs, observed_pair_recurrence=int(total_observed[0]),
                reference_pair_recurrence=float(total_null[:, 0].mean()),
                recurrence_ratio=float(total_observed[0]/total_null[:, 0].mean()),
                observed_identical=int(total_observed[1]), reference_identical=float(total_null[:, 1].mean()))


def pair_correlation(values):
    valid = np.isfinite(values)
    # Fixed complete-case channels give the raw and adjusted summaries the same dates.
    keep = valid.all(0)
    data = values[:, keep]
    active = data.std(0) > 0
    data = data[:, active]
    assert data.shape[1] > 2
    correlation = np.corrcoef(data, rowvar=False)[np.triu_indices(data.shape[1], 1)]
    return dict(channels=data.shape[1], median_signed=float(np.median(correlation)),
                median_absolute=float(np.median(abs(correlation))),
                p90_absolute=float(np.quantile(abs(correlation), .90)))


def market_data(market, original):
    prices, valid, (train_end, test_start), _ = load_market(market)
    core = valid[:train_end].all(0)
    prices, valid = prices[:, core], valid[:, core]
    x, e, _ = features(prices, valid)
    positives = x[35:train_end, :, 9]
    floor = max(1e-8, float(np.quantile(positives[np.isfinite(positives) & (positives > 0)], .01)))
    origins, targets, eligibility = [], [], []
    raw_rows, scale_rows = [], []
    anchor = np.arange(prices.shape[1]) % 5 == 0
    for t in range(test_start, len(prices)-1):
        allowed = e[t-15:t+1].all(0)
        eligible = np.flatnonzero(allowed)
        if len(eligible) < 10 or not valid[t+1, eligible].all():
            continue
        raw = prices[t+1, eligible]/prices[t, eligible] - 1
        winner = eligible[top_indices(raw, 10)]
        scales = x[t, eligible, 9]
        shortlist = eligible[top_indices(scales, int(original[t]["candidate_size"]))]
        assert int(np.isin(winner, shortlist).all()) == int(original[t]["containment"])
        assert abs(np.isin(winner, shortlist).mean() - float(original[t]["recall"])) < 1e-12
        origins.append(t)
        targets.append(set(map(int, winner)))
        eligibility.append(allowed)
        reference = np.median(raw[anchor[eligible]])
        keep = ~anchor[eligible]
        r = np.full(prices.shape[1], np.nan)
        z = r.copy()
        r[eligible[keep]] = raw[keep]
        z[eligible[keep]] = (raw[keep] - reference)/np.maximum(scales[keep], floor)
        raw_rows.append(r[~anchor])
        scale_rows.append(z[~anchor])
    assert set(origins) == original.keys()
    raw = np.asarray(raw_rows)
    adjusted = np.asarray(scale_rows)
    positive_share = np.nanmean(np.where(np.isfinite(adjusted), adjusted > 0, np.nan), axis=1)
    pool = adjusted[np.isfinite(adjusted)]
    diagnostic = dict(raw_correlation=pair_correlation(raw),
                      adjusted_correlation=pair_correlation(adjusted),
                      daily_positive_share_p10_p90=list(np.quantile(positive_share, [.1, .9])),
                      above_two=float(np.mean(pool > 2)), below_minus_two=float(np.mean(pool < -2)),
                      pooled_finite=len(pool))
    return origins, targets, np.array(eligibility), diagnostic


def nonfinancial_data(dataset):
    from nonfinancial_mlj import prepare
    _, winners, split, origins, metadata = prepare(dataset)
    protocol = json.loads((HERE/"nonfinancial_mlj_v9/protocol.json").read_text(encoding="utf-8"))
    assert metadata["source_sha256"] == protocol["datasets"][dataset]["source_sha256"]
    test = split[-1]
    return [int(t) for t in origins[test]], [set(map(int, target)) for target in winners[test]], np.ones((len(test), 64), dtype=bool)


def pair_decoders(dataset, name, origins, exact, marginal, budget):
    assert exact.keys() == marginal.keys() == {(s, t) for s in SEEDS for t in origins}
    plus = minus = 0
    gains = []
    for key in sorted(exact):
        a, b = exact[key], marginal[key]
        diff = int(a["containment"]) - int(b["containment"])
        plus += diff == 1
        minus += diff == -1
        if "exact_minus_marginal_probability" in a:
            gain = float(a["exact_minus_marginal_probability"])
            assert gain >= -1e-10
            assert abs(gain - (float(a["model_probability"])-float(b["model_probability"]))) < 1e-10
            gains.append(gain)
    result = dict(dataset=dataset, head=name, budget=budget, decisions=len(exact), exact_only=plus,
                  marginal_only=minus, smallest_reported_size=min(int(r["candidate_size"]) for r in exact.values())
                  if "candidate_size" in next(iter(exact.values())) else int(budget))
    if gains:
        result.update(model_gain_over_one_ppm=int(np.count_nonzero(np.asarray(gains) > 1e-6)),
                      model_gain_p95_ppm=float(np.quantile(gains, .95)*1e6))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    financial = list(rows(HERE/"neural_benchmark/frontiers.csv"))
    controls = list(rows(HERE/"neural_benchmark/controls_frontiers.csv"))
    block_rows, decoder_rows = [], []
    summary = dict(scope="Retrospective same-period diagnostics. No models were fit.", datasets={})
    for dataset in (*MARKETS, *DATASETS):
        if dataset in MARKETS:
            original = {int(r["origin"]): r for r in controls if r["market"] == dataset
                        and r["model"] == "Volatility20" and float(r["fraction"]) == .9}
            origins, targets, eligible, residuals = market_data(dataset, original)
            smallest = min(int(r["candidate_size"]) for r in financial if r["market"] == dataset)
            d = dict(target_size=10, minimum_benchmark_size=smallest, residual_diagnostics=residuals)
            for budget in (.1, .2, .4, .6, .8, .9, 1.):
                policies = [{(int(r["seed"]), int(r["origin"])): r for r in financial if r["market"] == dataset
                             and r["model"] == label and float(r["fraction"]) == budget}
                            for label in ("Ordered_joint", "Ordered_joint_marginal_ablation")]
                decoder_rows.append(pair_decoders(dataset, "ordered", origins, *policies, budget))
        else:
            origins, targets, eligible = nonfinancial_data(dataset)
            d = dict(target_size=4, minimum_benchmark_size=8)
            for head in ("ordered", "exceptions2"):
                rr = [(s, r) for s in SEEDS for r in rows(HERE/f"nonfinancial_mlj_v9/{dataset}_{head}_{s}.csv")]
                for budget in (8, 16, 24, 32, 48, 56, 64):
                    policies = [{(s, int(r["origin"])): r for s, r in rr if r["policy"] == f"{head}_{decoder}"
                                 and int(r["budget"]) == budget} for decoder in ("exact", "marginal")]
                    decoder_rows.append(pair_decoders(dataset, head, origins, *policies, budget))
        d.update(origins=len(origins), **recurrence(dataset, targets, eligible, block_rows))
        d["block_length_sensitivity"] = {
            str(size): recurrence(dataset, targets, eligible, block_rows, block_length=size, replicates=32)
            for size in (32, 128)
        }
        summary["datasets"][dataset] = d
    summary["decoders"] = decoder_rows
    for name, records in (("recurrence_blocks.csv", block_rows), ("decoder_pairs.csv", decoder_rows)):
        with (args.out/name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            writer.writeheader()
            writer.writerows(records)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary["datasets"], indent=2))


if __name__ == "__main__":
    main()
