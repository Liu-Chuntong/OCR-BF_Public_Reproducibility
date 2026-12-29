# OCR-BF

OCR-BF (Observation-Conditioned Risk-Calibrated Batch Backfilling) is a
power-aware HPC scheduler. This repository includes the scheduler,
comparison policies, and scripts for analyzing replay results.

## Installation

Use Python 3.12. From the repository root, install the dependencies:

```sh
python -m pip install -r requirements.txt
```

The simulators use Numba for CPU execution. The first run may take longer
while Numba compiles the simulation kernels.

## Run a Replay

The source release does not bundle the processed PM100 replay inputs.
Before running a replay, obtain the processed inputs separately and place
`jobs.parquet`, `predictions.parquet`, and `power.f32` in `experiment/data/`.
The verification runner checks these files against the frozen input hashes.

Run OCR-BF at a 350 kW power budget and a 1% exceedance target:

```sh
python experiment/replay/code/run_ocrbf.py --budgets 350 --targets 0.01
```

Omit `--budgets` and `--targets` to run all nine scenarios. By default,
the runner resumes completed scenarios under `experiment/replay/results/`.
To start a fresh run, pass `--output-dir` with a new directory.

The replay writes job schedules, power telemetry, and CSV metrics for mean
waiting time, mean bounded slowdown, and the fraction of active 20-second
monitoring readings above the power budget.

## Run the Benchmarks

```sh
python experiment/replay/code/run_table2.py
```

This runs OCR-BF alongside DPB-BF, MIR-BF, GLOBAL-RC20, SCAR-RC20,
KS-Stretch, and EASY-Fixed. It also runs EASY-Uncapped as a node-only
reference. The runner uses fixed parameters and does not retune the policies.
Combined metrics are written to `experiment/replay/results/`.

## Configuration

`config/paper_parameters.json` documents the replay defaults, calibration
ranges, and baseline settings. Frozen controller gains are stored in
`experiment/calibration/results_final/`. The primary replay uses 980 nodes,
a 20-second monitoring interval, and power budgets of 350, 500, and 650 kW
at exceedance targets of 1%, 2%, and 5%.

OCR-BF uses a 64-job candidate window and a 256-expansion search limit.
KS-Stretch scans the full queue. Its Gaussian multiplier and EASY-Fixed's
power margin are configured separately for each budget and target.

## Repository Layout

- `experiment/replay/code/`: scheduler, baseline runners, solver checks,
  ablations, and analysis scripts.
- `experiment/code/`: shared simulation, prediction, and metric utilities.
- `experiment/data/`: local directory for processed replay inputs.
- `config/`: primary replay and calibration settings.
- `reference/`: reference metrics used by the OCR-BF verification runner.
- `artifacts/`: local directory for calibration, replay, and audit outputs.

Some archived analysis scripts require intermediate files that are not
included in the package.

## Data and License

The replay inputs are derived from *PM100: A Job Power Consumption Dataset
of a Large-Scale HPC System*, by F. Antici, M. Seyedkazemi Ardebili,
A. Bartolini, and Z. Kiziltan. Zenodo, 2023. DOI: `10.5281/zenodo.10127767`.
Consult the dataset's terms separately before redistributing the data.

The source code is distributed under the MIT License; see `LICENSE`.
