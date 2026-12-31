"""Rebuild manuscript Tables 2 and 3 from archived per-origin records."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

SEEDS = ("1729", "2026", "31415", "2718", "57721")
FIN = {
    "StockMixer_adapted": "StockMixer (adapted)", "MASTER_adapted": "MASTER (adapted)",
    "Transformer_point": "Point Transformer", "Ordered_joint": "Ordered joint (exact)",
    "Ordered_joint_marginal_ablation": "Joint model, marginal sets",
    "Volatility20": "Volatility (20 days)", "Ridge": "Ridge", "Momentum20": "Momentum (20 days)",
}
NON = {
    "persistence": "Persistence", "trailing24": "Trailing 24-row mean", "seasonal_week": "Weekly analogue",
    "point_bce": "Point BCE", "ordered_marginal": "Ordered, marginal", "ordered_exact": "Ordered, exact",
    "exceptions2_marginal": "Exceptions, marginal", "exceptions2_exact": "Exceptions, exact",
}
FRACTIONS = (.1, .2, .4, .6, .8, .9, 1.)
FIN_ORIGINS = {"NASDAQ": 232, "SP500": 351}
NON_ORIGINS = {"electricity": 1052, "traffic": 702}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def stats(values):
    values = list(values)
    return {"n_seeds": len(values) if len(values) > 1 else 0, "mean": st.mean(values),
            "sample_sd": st.stdev(values) if len(values) > 1 else None,
            "sample_variance": st.variance(values) if len(values) > 1 else None}


def collect(root):
    data = defaultdict(dict)
    origins = {}
    hashes = {}

    def store(groups, n_origins, metrics):
        for (dataset, model, budget, seed), g in groups.items():
            observed = {t for t, *_ in g}
            require(len(g) == len(observed) == n_origins[dataset], f"Missing or duplicate origins: {dataset}/{model}/{budget}/{seed}")
            require(origins.setdefault(dataset, observed) == observed, f"Nonmatching origins: {dataset}/{model}/{budget}/{seed}")
            for j, metric in enumerate(metrics, 1):
                k = dataset, model, budget, metric
                require(seed not in data[k], f"Duplicate group: {k}/{seed}")
                data[k][seed] = st.mean(row[j] for row in g)

    def tracked(path, expected=None):
        actual = sha256(path)
        require(expected is None or expected == actual, f"SHA-256 mismatch: {path}")
        hashes[path.relative_to(root).as_posix()] = actual
        return path

    for folder, filename, expected_cases in [
        ("neural_benchmark", "frontiers.csv", 30),
        ("master_benchmark", "frontiers.csv", 10),
        ("neural_benchmark", "controls_frontiers.csv", 0),
    ]:
        manifest = read_json(tracked(root / folder / "completion.json")) if expected_cases else None
        if manifest:
            require(manifest["status"] == "completed" and len(manifest["cases"]) == expected_cases,
                    f"Incomplete benchmark: {folder}")
        path = tracked(root / folder / filename, manifest["raw_output_sha256"][filename] if manifest else None)
        groups = defaultdict(list)
        for row in rows(path):
            budget, hit, recall, rankic = (float(row[k]) for k in ("fraction", "containment", "recall", "rankic"))
            require(hit in (0, 1) and 0 <= recall <= 1 and (recall == 1) == bool(hit) and abs(rankic) <= 1,
                    f"Invalid financial outcome in {path}")
            key = row["market"], row["model"], budget, row["seed"]
            groups[key].append((int(row["origin"]), hit, recall, rankic))
        store(groups, FIN_ORIGINS, ("containment", "recall", "rankic"))

    nf = root / "nonfinancial_mlj_v9"
    protocol = read_json(tracked(nf / "protocol.json"))
    budgets = tuple(protocol["budgets"])
    require(protocol["status"] == "complete" and budgets == (8, 16, 24, 32, 48, 56, 64),
            "Incomplete or changed nonfinancial protocol")
    expected = {(d, m, s) for d in NON_ORIGINS for m in ("point_bce", "ordered", "exceptions2") for s in SEEDS}
    runs = protocol["runs"]
    require(len(runs) == 30 and {(r["dataset"], r["model"], str(r["seed"])) for r in runs} == expected,
            "Missing or duplicate nonfinancial fits")

    def read_nonfinancial(dataset, seed, path, policies):
        groups = defaultdict(list)
        for row in rows(path):
            budget, hit, recall = int(row["budget"]), int(row["containment"]), float(row["recall"])
            require(hit in (0, 1) and recall in (0, .25, .5, .75, 1) and (recall == 1) == bool(hit),
                    f"Invalid nonfinancial outcome in {path}")
            groups[dataset, row["policy"], budget, seed].append((int(row["origin"]), hit, recall))
        require(set(groups) == {(dataset, p, b, seed) for p in policies for b in budgets}, f"Incomplete policy grid: {path}")
        store(groups, NON_ORIGINS, ("containment", "recall"))

    for d in NON_ORIGINS:
        read_nonfinancial(d, "deterministic", tracked(nf / f"{d}_deterministic.csv"), tuple(NON)[:3])
    for run in runs:
        d, m, seed = run["dataset"], run["model"], str(run["seed"])
        read_nonfinancial(d, seed, tracked(nf / f"{d}_{m}_{seed}.csv", run["metric_sha256"]),
                          (m,) if m == "point_bce" else (m + "_exact", m + "_marginal"))

    expected_keys = {}
    for datasets, models, grid, metrics, controls in [
        (FIN_ORIGINS, FIN, FRACTIONS, ("containment", "recall", "rankic"), tuple(FIN)[-3:]),
        (NON_ORIGINS, NON, budgets, ("containment", "recall"), tuple(NON)[:3]),
    ]:
        expected_keys.update({(d, m, b, met): {"deterministic"} if m in controls else set(SEEDS)
                              for d in datasets for m in models for b in grid for met in metrics})
    require(data.keys() == expected_keys.keys(), "Missing or extra model/budget/metric combinations")
    for k, v in data.items():
        require(v.keys() == expected_keys[k], f"Incorrect seeds: {k}")
    return data, hashes


def replay_calibration(root):
    p = root / "theory_v7" / "calibration_replay.json"
    meta = read_json(p)
    alpha, zeta, H = (meta[k] for k in ("alpha", "zeta", "nonfull_policies"))
    require((alpha, zeta, H) == (.1, .05, 6), "Unexpected calibration replay protocol")
    require(len(meta["records"]) == 20, "Incomplete frozen replay")
    out = {}
    for market, n in {"NASDAQ": 118, "SP500": 126}.items():
        rr = [r for r in meta["records"] if r["market"] == market]
        require({(str(r["seed"]), r["rule"]) for r in rr} ==
                {(s, rule) for s in SEEDS for rule in ("bonferroni", "fixed_sequence")}, f"Incomplete replay: {market}")
        require(all(r["calibration_days"] == n and len(r["misses"]) == H for r in rr), f"Incorrect calibration count: {market}")
        cdf = [math.fsum(math.comb(n, j) * alpha**j * (1-alpha)**(n-j) for j in range(i+1)) for i in range(n+1)]
        nonfull = {rule: [r["containment"] for r in rr if r["rule"] == rule and r["selected_fraction"] < 1]
                   for rule in ("bonferroni", "fixed_sequence")}
        out[market] = {
            "calibration_days": n, "hoeffding_penalty": math.sqrt(math.log(2*(H+1)/zeta)/(2*n)),
            "max_passing_misses_bonferroni": max(i for i, v in enumerate(cdf) if v <= zeta/H),
            "max_passing_misses_first_fixed_test": max(i for i, v in enumerate(cdf) if v <= zeta),
            "observed_misses_90pct": [r["misses"][-1] for r in rr if r["rule"] == "fixed_sequence"],
            "test_containment_nonfull": nonfull,
        }
    return {"calibration_replay_sha256": sha256(p),
            "min_hoeffding_n_at_zero_misses": math.ceil(math.log(2*(H+1)/zeta)/(2*alpha**2)), "markets": out}


def export(root, out, manuscript=None):
    data, hashes = collect(root)
    out.mkdir(parents=True, exist_ok=True)
    def cell(d, m, b, met):
        return stats(data[d, m, b, met].values())

    def formatted(a, scale, digits, join, deterministic):
        return (f"{scale*a['mean']:.{digits}f}" +
                (deterministic if a["sample_sd"] is None else join + f"{scale*a['sample_sd']:.{digits}f}"))

    all_rows = []
    for n, models, targets, fields, label in [
        (2, FIN, FIN_ORIGINS, ((.6, "recall", 100, 2), (.9, "containment", 100, 2), (.9, "rankic", 1, 4)), "tab:journalcomparison"),
        (3, NON, NON_ORIGINS, tuple((b, "containment", 100, 2) for b in (16, 32, 48)), "tab:nonfinancial"),
    ]:
        raw, tex = [], []
        for d in targets:
            for i, (m, name) in enumerate(models.items()):
                row = [d.replace("SP500", r"S\&P500") if n == 2 else d.title() if i == 0 else "", name]
                for b, met, scale, digits in fields:
                    a = cell(d, m, b, met)
                    raw.append(dict(dataset=d, method=m, budget=b, metric=met, test_origins=targets[d], **a))
                    row.append(formatted(a, scale, digits, r"\meanpm{}" if n == 2 else r" $\pm$ ", " (D)" if n == 2 else ""))
                tex.append(" & ".join(row) + r"\\")
        with (out / f"table_{n}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw[0]))
            writer.writeheader()
            writer.writerows(raw)
        (out / f"table_{n}_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
        all_rows += raw
        if manuscript:
            matches = [t for t in re.findall(r"\\begin\{table\}.*?\\end\{table\}", manuscript.read_text(encoding="utf-8"), re.S)
                       if r"\label{" + label + "}" in t]
            require(len(matches) == 1, f"Cannot find manuscript table {n}")
            actual = matches[0].split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0].replace(r"\midrule", "")
            require("".join(actual.split()) == "".join("".join(tex).split()), f"Manuscript table {n} differs from replay")

    paired = {}
    for d in FIN_ORIGINS:
        j = data[d, "Ordered_joint", .9, "containment"]
        m = data[d, "Ordered_joint_marginal_ablation", .9, "containment"]
        v = data[d, "Volatility20", .9, "containment"]["deterministic"]
        paired[d] = {"exact_minus_marginal": stats(j[s] - m[s] for s in SEEDS),
                     "exact_minus_volatility": stats(j[s] - v for s in SEEDS)}
    audit = {"python": sys.version.split()[0], "third_party_dependencies": [], "verified_manuscript_rows": manuscript is not None,
             "neural_training_runs": {"financial": 40, "nonfinancial": 30}, "table_cells": len(all_rows),
             "raw_and_protocol_sha256": hashes, "financial_90pct_paired_differences": paired,
             "calibration_diagnostic": replay_calibration(root)}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Recomputed {len(all_rows)} Table 2/3 cells from archived per-origin records -> {out}")
    if manuscript:
        print("All displayed rows in Tables 2 and 3 match the manuscript.")
    return data, audit


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-root", type=Path, default=base / "reproducibility/experiments/topk")
    parser.add_argument("--out", type=Path, default=Path("reproduced_tables"))
    parser.add_argument("--check-manuscript", type=Path, default=(base / "manuscript_table_snapshot.tex"
                        if (base / "manuscript_table_snapshot.tex").is_file() else None))
    args = parser.parse_args()
    export(args.records_root, args.out, args.check_manuscript)
