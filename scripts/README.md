# `scripts/` — Data Processing & Experiment Utilities

This directory contains **standalone utilities and orchestration scripts** for working with datasets, logs, and experiment outputs produced by **FIRCE** and **FIRE**.

These scripts are **not part of the core library API**. They are designed for:
- research workflows
- dataset preparation
- experiment automation
- post-processing and analysis

All scripts are intended to be run from the **repository root** using `uv`.

---

## Overview

The scripts support common workflows:

- labeling and preparing datasets
- merging experiment outputs
- aggregating and scraping performance metrics
- running simulations and pipelines
- scanning network devices (for data collection)
- executing jobs on HPC systems (SLURM)

---

## Directory Layout

```text
scripts/
├── labeling.py               # Apply labels to unlabeled datasets
├── merge.py                  # Merge multiple CSV datasets
├── overall_perf_stats.py     # Aggregate performance metrics
├── overall_stats_scraper.py  # Extract structured stats from logs
├── scanner.py                # Network/device scanning utility
├── run_sim.sh                # FIRCE simulation wrapper
├── legacy/                   # Retired launchers (run_xseciot.sh, slurm.sh, d3_study_a.sh, phase1_smoke.sh)
├── slurm/                    # submit.sh launcher + job.sbatch for every simulation type
└── README.md
```

---

## Components

| Script                         | Purpose                                                                         |
| ------------------------------ | ------------------------------------------------------------------------------- |
| **`labeling.py`**              | Assigns ground-truth labels to unlabeled flow datasets                          |
| **`merge.py`**                 | Combines multiple CSV datasets into a single file                               |
| **`overall_perf_stats.py`**    | Aggregates metrics (accuracy, precision, recall, F1) across runs                |
| **`overall_stats_scraper.py`** | Parses logs into structured/tabular outputs                                     |
| **`scanner.py`**               | Scans network devices (e.g., ports, OS detection) for data collection workflows |
| **`run_sim.sh`**               | Convenience wrapper for FIRCE simulation runs                                   |
| **`legacy/run_xseciot.sh`**           | Launches full XSecIoT pipeline (data → FIRCE)                                   |
| **`legacy/slurm.sh`**                 | Example SLURM script for running experiments on HPC clusters                    |

---

## Requirements

* Python **3.11+**
* `uv`

Install dependencies from the repository root:

```bash
uv sync
```

---

## Usage

All scripts are run from the repository root.

### General pattern

```bash
uv run scripts/<script_name>.py [arguments]
```

View CLI options:

```bash
uv run scripts/<script_name>.py --help
```

---

## Common Workflows

### Label a dataset

```bash
uv run scripts/labeling.py \
  --dataset_path datasets/CEFlows2/CEFlows2_merged.csv
```

---

### Merge labeled datasets

```bash
uv run scripts/merge.py \
  --dataset_path datasets/CEFlows2/indiv
```

---

### Aggregate performance statistics

```bash
uv run scripts/overall_perf_stats.py
```

With explicit log directory:

```bash
uv run scripts/overall_perf_stats.py \
  --log_dir logging
```

---

### Extract structured stats from logs

```bash
uv run scripts/overall_stats_scraper.py
```

```bash
uv run scripts/overall_stats_scraper.py \
  --log_dir logging
```

---

### Run FIRCE simulation (wrapper)

```bash
bash scripts/run_sim.sh
```

---

### Run full pipeline

```bash
bash scripts/legacy/run_xseciot.sh
```

---

### Scan network devices

```bash
uv run scripts/scanner.py \
  --targets 192.168.1.0/24 \
  --output-dir logging/scans
```

---

## Integration with Makefile

Many of these scripts are exposed via `Makefile` targets:

```bash
make bin-label UNLABELED_DATASET_PATH=datasets/CEFlows2/CEFlows2_merged.csv
make merge LABELED_DATASET_PATH=datasets/CEFlows2/indiv
make overall-perf
make overall-scrape
```

Using the Makefile is recommended for reproducibility and consistency.

---

## Data & Output Conventions

* **Input datasets**: `datasets/`
* **Logs / outputs**: `logging/`
* **Models**: `binary_models/`, `multiclass_models/`

Scripts assume schemas produced by FIRCE pipelines.

---

## HPC Usage (SLURM)

`scripts/slurm/lab_day.sh` submits every deck simulation in one command; `scripts/slurm/submit.sh` is the per-profile launcher it calls, and `scripts/slurm/job.sbatch` is the job body. `scripts/legacy/slurm.sh` is a legacy wrapper with hardcoded paths.

### Lab day

On the lab machine, preview first, then submit:

```bash
make lab-day ARGS=--dry-run        # or: bash scripts/slurm/lab_day.sh --dry-run
make lab-day                       # or: bash scripts/slurm/lab_day.sh
```

`lab_day.sh` runs a preflight (no `sbatch`), prints one `WARNING:` line per profile whose inputs are missing (RG3 configs and data, LLM checkpoints under `models/` or `$FIRCE_LLM_MODEL_ROOT`, the CETrain, UNSW, CIC and CEFlows2 CSVs), then calls `submit.sh` once per profile with no job dependencies and prints a summary line. Warnings never abort. If an `sbatch` fails, it stops, exits non-zero and lists the profiles not submitted. Narrow the set with `--only a,b,c,c-llm,d2-sweep,tau-sweep,guarded-sweep` or `--skip ...`; `--seeds` and `--runPrefix` pass through to `submit.sh`.

| Profile | Array tasks | What one task is |
| --- | --- | --- |
| `study-a` | 5 | one seed |
| `study-b` | 5 | one seed |
| `study-c` | 5 | one seed |
| `study-c-llm` | 5 | one seed (4 models x 3 strategies, 1 GPU) |
| `d2-sweep` | 15 | one (source, seed) |
| `tau-sweep` | 25 | one (tau_d, seed) |
| `guarded-sweep` | 15 | one (source, seed), with `--guarded` |

`guarded-sweep` runs the d2 grid minus the `none` CE type, 300 runs (3 sources x 5 seeds x 4 CE types x 5 runs), with `--guarded` on every `firce` call, so each retrain swap passes the macro-F1 holdout check. Guarded maintenance judges the candidate against the incumbent on the newest `--guardedHoldout` fraction of the retrain buffer, scored against the per-row ground truth that the simulation already holds (stored in a separate buffer column that is only written on `--guarded` runs and never reaches training features or the monitor fit). That is a simulation upper bound: a live stream without labels has no ground truth, and the guard defers with reason `no ground truth` instead of falling back to the running model's own predictions. A promotion is re-checked on the next slice and rolled back if it regresses. The drift monitor is refit only when the artifacts change (a promotion, or a rollback that restores the predecessor); a deferral leaves the monitor as it was. Each run writes its decisions to `logging/<chunk_size_N|ac>/<dataset>/<model>_<ce>_<type>_<seed>_<run>_guarded_decisions.json` (every entry carries `label_source: buffer_ground_truth`) and logs `[==OVERALL SIM STATS==] Guarded Promotions|Deferrals|Rollbacks|Keeps: <n>` lines that `overall_stats_scraper.py` parses. `none` is omitted because it never retrains, so a guarded run would duplicate it; the d2-sweep `none` run is the baseline. That is 80% of d2-sweep's 375 runs, but not 80% of its time: the omitted `none` runs are the cheapest, and every guarded run adds holdout scoring; pass `lab_day.sh --skip guarded-sweep` when cluster time is short.

Every job asks for `7-00:00:00`. Check the partition allows it before submitting:

```bash
sinfo -o '%P %l'
```

If the `batch` partition's MaxTime is shorter, or you need another partition, set `SLURM_TIME` and `SLURM_PARTITION` (for example `SLURM_PARTITION=long SLURM_TIME=3-00:00:00 make lab-day`).

### Setup (once per clone)

1. `make sync-lean` (torch + dev, no xgboost).
2. Copy `datasets/RG3` into the clone.
3. On a node with network access, pre-fetch the LLM weights: `uv run python -m firce.novelty.llm_models fetch phi4-mini olmo2-7b granite33-8b llama31-8b`. Llama needs an HF token (`HF_TOKEN`) whose account accepted the Llama licence. Jobs run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

### Submitting

```bash
scripts/slurm/submit.sh [--seeds 17 42 67 92 117] [--runPrefix P] [--dry-run] PROFILE [PROFILE...]
scripts/slurm/submit.sh [--seeds ...] [--gpu] custom -- <firce.experiments args>
```

| Profile | Runs | GPU | Default time |
| --- | --- | --- | --- |
| `study-a` | `study-a-rg3` flags | no | 7 days |
| `study-b` | `study-b-rg3` flags | no | 7 days |
| `study-c` | `study-c-rg3` flags | no | 7 days |
| `study-c-llm` | `study-c-llm-rg3` flags (4 models x 3 strategies) | 1 | 7 days |
| `d2-sweep` | `bash scripts/run_sim.sh` Direction 2, one task per (source, seed) | 1 | 7 days |
| `tau-sweep` | `bash scripts/run_sim.sh` tau_d sweep, one task per (tau_d, seed) | 1 | 7 days |
| `guarded-sweep` | `bash scripts/run_sim.sh --guarded`, the d2-sweep grid with the guarded retrain swap, one task per (source, seed) | 1 | 7 days |
| `custom` | your `firce.experiments` args | with `--gpu` | 7 days |

All use the primary model (`--modelVariant feedforward --useMLP --ceType ice`). Several profiles can go in one call. `--dry-run` prints each `sbatch` command and submits nothing.

Seed profiles submit one array task per seed (default 17 42 67 92 117), throttled to three concurrent tasks (`--array=0-4%3`). Each task runs `--seeds <seed>` in its own run directory. Logs go to `logs/slurm/%x_%A_%a.out`.

### Overrides

Defaults are partition `batch`, 10 CPUs, 64G. Override with `SLURM_PARTITION`, `SLURM_CPUS`, `SLURM_MEM`, `SLURM_TIME`; `XSECIOT_ROOT` sets the directory the job runs in (default: the submit directory).

### Resuming

`study-c-llm` passes `--runId <prefix>-seed<seed>`; the prefix defaults to `study-c-llm-<YYYYMMDD-HHMMSS>`. Resubmit with the same `--runPrefix` to resume each seed's run directory and skip finished LLM arms.

---

## Direction 4 edge profiling

`firce.edge_profile` builds FIRCE's real runtime (trained artifacts and CE drift monitor, through `initialize_simulation_runtime`) and replays a flow CSV through `process_chunk`. One JSON records per-stage timings (ingest, features, inference, bookkeeping, drift, maintenance, reporting; bookkeeping is the per-row prediction checks, outcome recording and rolling-log append), mean and p99 per-flow latency (`latency_ms`), the per-chunk latency distribution (`chunk_latency_ms`), peak RSS and percent of device RAM, throughput, the config's `modelVariant`, `ceType`, `monitorType` and `useMLP`, and pass/fail fields for the slide 31 targets (mean latency <= 250 ms, p99 <= 1 s, memory <= 70% of device RAM, a soak of at least 24 h without a crash; `soak_completed_ok` is false for a shorter soak). The two positional arguments are the training CSV and the flow CSV; everything after `--` goes to FIRCE's own parser, so every firce flag works unchanged. `--load` selects `benign`, `attack` or `drift` stress; `--soakHours` takes fractions. Torch is required on every tier.

Latency definitions: per-flow latency is the time one row spends in features, inference and bookkeeping (outcome recording and the rolling-log append), plus an even share of the chunk-level ingest, reporting, drift and maintenance seconds; the mean target (<= 250 ms) uses it. Per-chunk latency (`chunk_latency_ms`) is the wall time of one `process_chunk` call, reported for reference only. Full-chunk per-flow latency (`flow_latency_full_chunk_ms`) charges each flow its own features, inference and bookkeeping seconds plus the whole, undivided chunk-level ingest, drift, maintenance and reporting seconds of its chunk, so a drift-triggered retrain that every flow in the chunk waits for shows in full without the chunk's row count adding to each flow's latency. The p99 target (<= 1 s, `p99_latency_ok`) uses the p99 of that full-chunk per-flow distribution; the mean target (<= 250 ms, `mean_latency_ok`) uses the even-share `latency_ms.mean`; `latency_ms.p99` stays as the even-share p99 for reference. A chunk that cleans to zero rows still contributes its stage seconds to the totals.

| Tier | Command |
| --- | --- |
| Jetson Orin Nano Super 8 GB | `uv run python -m firce.edge_profile train.csv flows.csv --out edge-jetson.json --soakHours 24 -- --modelVariant feedforward --useMLP` |
| MacBook Pro M1 Max 64 GB | `uv run python -m firce.edge_profile train.csv flows.csv --out edge-m1max.json --soakHours 24 -- --modelVariant feedforward --useMLP` |
| Acer Aspire A515-54 i5 8 GB | `uv run python -m firce.edge_profile train.csv flows.csv --out edge-acer.json --soakHours 24 -- --modelVariant rf` |
| Raspberry Pi 3 Model B 1 GB | `uv run python -m firce.edge_profile train.csv flows.csv --out edge-pi3.json --soakHours 24 -- --modelVariant xgb` |

CPU tiers use `--modelVariant rf` or `xgb`; the Jetson and M1 use feedforward with `--useMLP`. The Raspberry Pi tier needs a 64-bit OS with a CPU torch wheel, because the runtime imports torch. Pass `--deviceRamMb` when the detected RAM is not the device's. Quick check on any machine: `uv run python -m firce.edge_profile tests/fixtures/edge_flows.csv tests/fixtures/edge_flows.csv --out /tmp/edge.json -- --modelVariant dt --ceType ice --chunk_size 40 --useCircularLogger`.

---

## Notes

* These scripts are intentionally lightweight and loosely coupled
* They may assume specific dataset formats used in FIRCE experiments
* Errors are often due to schema mismatches — verify upstream pipeline outputs
* Deck vs code: the deck's τ_d is `--driftThreshold` in code, default 0.0 (any flagged row retrains); 0.5 is one point of the tau-sweep grid
* Deck vs code: Study B faithfulness is reported both as deletion-to-baseline and as Gaussian noise perturbation at s = 0.05, 0.1, 0.25 (`--studyBNoiseScales`; sigma = s x the per-feature std (ddof=0) of a seeded train sample of at most 5000 rows, recorded as `noise_reference = train`)

---

## Authors

Seth Barrett
Bradley Boswell
Swarnamugi Rajaganapathy
Lin Li
Gokila Dorai

