# OCBM | Budgeted subset prediction

Experiment code for *Budgeted subset prediction: information requirements and certified decisions*.

A shortlist succeeds when it retains every target. Given a fitted distribution over target sets, how much could exact search improve on ranking items by their individual inclusion probabilities?

This repository implements exact decoding for ordered conditional Bernoulli mixtures, a solver for exceptional items, and upper bounds on the gain from further search. The experiments compare fitted probabilities, paired outcomes and decoding time separately.

## Quick start

Use Python 3.13 with a virtual environment. From the repository root, run the following commands for a CPU check using synthetic data.

~~~sh
python -m pip install numpy==2.3.5
cd reproducibility/experiments/topk
python test_protocol.py
python test_ordered_theory.py
python test_stronger_theory.py
python verify_ocbm_boundaries.py --out ocbm_boundary_checks.json
~~~

The ordered solver check compares 540 solutions with exhaustive search. The certificate check writes 100 populations to **theory_v7/certificate_trials.json**. For each population, compare the best feasible prefix score, the exhaustive optimum and the upper bound. The fitted loss from returning the prefix solution is at most the upper bound minus the prefix score.

## Experiments

Install the full dependencies from the repository root with **python -m pip install -r requirements.txt**. Then run the experiment scripts from **reproducibility/experiments/topk**. Scripts write outputs beside the code. Use a fresh checkout for a new run to preserve earlier results.

| Experiment | Entry points in execution order |
|---|---|
| Neural likelihood and gradients | test_deep_joint.py |
| Synthetic populations and calibration | ordered_synthetic_audit.py |
| Financial panels | fetch_author_sources.py, audit_data.py, neural_benchmark.py, benchmark_master.py, benchmark_controls.py, membership_benchmark.py, replay_binomial_calibration.py |
| Electricity and Traffic | nonfinancial_mlj.py, ocbm_tight_budget.py, ocbm_group_ablation.py |
| Mixture bounds and timing | certificate32.py, certificate_audit.py after nonfinancial_mlj.py |
| Paired outcomes | ocbm_gap_diagnostics.py --out gap_diagnostics after the financial and channel runs |
| HotpotQA | joint_value.py, evidence_seeds.py, search_audit.py |

Run each file with Python. The five neural initializations share test origins. Their dispersion measures training variability. The stopping rule bounds loss under the fitted distribution. A guarantee on future misses needs separate assumptions and calibration data.

## Data layout

Obtain the following inputs from their providers under the applicable terms. Paths start at **reproducibility/data**.

- [StockMixer](https://github.com/SJTU-DMTai/StockMixer/tree/cce13598afd3ff33ae317700a85ae08db0554652) uses stockmixer/dataset/NASDAQ/{price_data,mask_data,gt_data}.pkl and stockmixer/dataset/SP500/SP500.npy. The loader checks the [file hashes](reproducibility/data/manifest.json).
- [Time-Series-Library](https://github.com/thuml/Time-Series-Library) uses timeseries/electricity/electricity.csv and timeseries/traffic/traffic.csv with hourly rows and a leading timestamp.
- [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) uses the distractor validation split at hotpotqa_distractor_validation.parquet. The feature loader checks the file hash before splitting by question ID.

The financial baseline downloader obtains StockMixer and MASTER from the upstream commits listed in [author_sources.json](reproducibility/experiments/topk/author_sources.json) and verifies SHA-256 digests. Raw data, upstream model sources and trained checkpoints are excluded.

## Rebuild the comparison tables

After training the financial and channel models and running the calibration replay, return to the repository root and run **python reproduce_tables_v11.py**. It reads per-origin records and writes Tables 2 and 3 and an audit to **reproduced_tables/**. To use an existing experiment archive, pass **--records-root** followed by its experiments/topk directory. The table replay uses only the Python standard library. Training and timing can vary by hardware and software environment.
