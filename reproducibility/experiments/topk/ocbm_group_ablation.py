import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import nonfinancial_mlj as benchmark
from deep_joint_model import OrderedDeepJointWinner, subset_log_probability
from fast_ordered_solver import inclusion_marginals

HERE = Path(__file__).resolve().parent
OUT = HERE / "ocbm_group_ablation"


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = dict(status="running", device=device, torch=torch.__version__, runs=[])
    for dataset in ["electricity", "traffic"]:
        xx, yy, (train, valid, test), origins, meta = benchmark.prepare(dataset)
        x, y = torch.tensor(xx, device=device), torch.tensor(yy, device=device)
        for groups in [1, 4]:
            benchmark.OrderedDeepJointWinner = lambda **args: OrderedDeepJointWinner(groups=groups, **args)
            for seed in benchmark.SEEDS:
                start = time.time()
                model, epochs, steps, selected = benchmark.train(x, y, train, valid, "ordered", seed, device)
                model.eval()
                nll, records = [], []
                with torch.no_grad():
                    for ids in np.array_split(test, math_ceil(len(test)/64)):
                        lw, lg, _ = model(x[ids])
                        nll.extend((-subset_log_probability(lw, lg, y[ids])).cpu().numpy().tolist())
                        weights = torch.exp(lw.double()).cpu().numpy()
                        gates = torch.softmax(lg.double(), -1).cpu().numpy()
                        for idx, w, p in zip(ids, weights, gates):
                            marginal = inclusion_marginals(w, p, 4)
                            order = np.argsort(-marginal, kind="stable")
                            for budget in [4, 7, 32]:
                                records.append([int(origins[idx]), budget, int(np.isin(yy[idx], order[:budget]).all())])
                name = f"{dataset}_g{groups}_{seed}"
                torch.save(model.state_dict(), OUT/f"{name}.pt")
                with (OUT/f"{name}.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["origin", "budget", "containment"])
                    writer.writerows(records)
                report["runs"].append(dict(dataset=dataset, groups=groups, seed=seed, steps=steps,
                                           selected_epoch=selected, epochs=epochs, test_nll=float(np.mean(nll)),
                                           source_sha256=meta["source_sha256"], seconds=time.time()-start))
                (OUT/"protocol.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(name, round(time.time()-start, 1), flush=True)
        del x, y
    report["status"] = "complete"
    (OUT/"protocol.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def math_ceil(value):
    return int(np.ceil(value))


if __name__ == "__main__":
    main()
