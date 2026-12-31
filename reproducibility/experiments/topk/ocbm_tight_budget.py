import csv
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import nonfinancial_mlj as benchmark
from deep_joint_model import DeepJointWinner, OrderedDeepJointWinner
from exception_deep_joint import ExceptionDeepJointWinner

HERE = Path(__file__).resolve().parent
OUT = HERE / "ocbm_tight_budget"


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    benchmark.BUDGETS = [4, 5, 6, 7, 8]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    protocol = json.loads((HERE/"nonfinancial_mlj_v9/protocol.json").read_text())
    report = dict(status="running", budgets=benchmark.BUDGETS, device=device, training_runs=0, runs=[])
    means = defaultdict(list)
    for dataset in ["electricity", "traffic"]:
        x_np, y, (_, _, ids), t, meta = benchmark.prepare(dataset)
        assert meta["source_sha256"] == protocol["datasets"][dataset]["source_sha256"]
        x = torch.tensor(x_np, device=device)
        base = []
        for idx in ids:
            for name, col in [("persistence", 2), ("trailing24", 9), ("seasonal_week", 13)]:
                order = np.argsort(-x_np[idx, :, -1, col], kind="stable")
                for m in benchmark.BUDGETS:
                    benchmark.measure(base, int(t[idx]), y[idx], m, name, order[:m])
        benchmark.save_rows(OUT/f"{dataset}_deterministic.csv", base)
        for seed in benchmark.SEEDS:
            for name, cls in [("point_bce", DeepJointWinner), ("ordered", OrderedDeepJointWinner), ("exceptions2", ExceptionDeepJointWinner)]:
                start = time.time()
                tag = f"{dataset}_{name}_{seed}"
                checkpoint = HERE/f"nonfinancial_mlj_v9/{tag}.pt"
                reference = next(r for r in protocol["runs"] if (r["dataset"], r["model"], r["seed"]) == (dataset, name, seed))
                assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == reference["checkpoint_sha256"]
                model = cls(lookback=8, features=14, hidden=32, regimes=4).to(device)
                model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                records, nll, checks = benchmark.assess(model, name, x, y, t, ids)
                benchmark.save_rows(OUT/f"{tag}.csv", records)
                groups = defaultdict(list)
                for row in records:
                    groups[row[1], row[2], "containment"].append(row[3])
                    if row[6] is not None:
                        groups[row[1], row[2], "model_gain"].append(row[6])
                for (policy, budget, metric), values in groups.items():
                    means[dataset, policy, budget, metric].append(statistics.mean(values))
                report["runs"].append(dict(dataset=dataset, model=name, seed=seed, checkpoint_sha256=reference["checkpoint_sha256"],
                                           seconds=time.time()-start, nll=nll, order_checks=checks))
                (OUT/"protocol.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(tag, round(time.time()-start, 1), flush=True)
        del x
    summary = [dict(dataset=d, policy=p, budget=b, metric=m, mean=statistics.mean(v),
                    sd=statistics.stdev(v), variance=statistics.variance(v)) for (d, p, b, m), v in means.items()]
    with (OUT/"summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    report["status"] = "complete"
    (OUT/"protocol.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("COMPLETE", len(report["runs"]), flush=True)


if __name__ == "__main__":
    main()
