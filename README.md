# Graph Learning for Counterfactual Estimation of Traffic Accident Spillovers

Research code for evaluating road-network topology in traffic forecasting and counterfactual crash-effect estimation. The study combines matched crash event studies with synthetic interventions of known effect and compares recent-only with historically augmented training.

## Data

- [Chicago Traffic Tracker, 2018–2023](https://data.cityofchicago.org/d/sxs8-h27x)
- [Chicago Traffic Tracker, 2024–2026](https://data.cityofchicago.org/d/4g9f-3jbs)
- [Chicago traffic crashes](https://data.cityofchicago.org/d/85ca-t3if)

The frozen road network and segment reference are included in `data/` (© OpenStreetMap contributors, ODbL). Historical and recent speed archives are processed separately. Data acquisition and preparation are handled by the pipeline.

## Installation

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

## Run locally

Experiments can run on CPU or CUDA without Slurm. Full data preparation downloads several years of records and requires substantial time and storage.

```bash
uv run python run.py prepare --data-dir data --out outputs
uv run python run.py forecast --task 0 --device cpu --data-dir data --out outputs
uv run python run.py report --out outputs
```

Each command runs one stage or experiment arm. List unfinished tasks with:

```bash
uv run python run.py pending --out outputs
```

Run the remaining stage and task combinations defined in [`experiments.py`](traffic_spillovers/experiments.py). Reports remain partial until all required experiments finish.

## Run on Rivanna

Configure `ACCOUNT`, partitions, and GPU resources in [`hpc/submit.sh`](hpc/submit.sh) for your Slurm allocation. Commit your changes before submitting. The script runs experiments from a snapshot of the latest commit to ensure reproducibility.

```bash
export CHICAGO_DATA_APP_TOKEN=...  # optional
export DATA_DIR=/scratch/$USER/traffic-spillovers/data
export OUT_DIR=/scratch/$USER/traffic-spillovers/outputs
bash hpc/submit.sh --preflight
```

Check the preflight results and resource usage before submitting the remaining experiments.

```bash
squeue --me
sacct -S now-14days -o JobID%22,JobName%22,State,Elapsed,MaxRSS
bash hpc/submit.sh --resume
```

For a fresh full submission, use `bash hpc/submit.sh`. The `--resume` option runs incomplete experiments while preserving completed results.

## Results

Final tables, figures, and `result_index.csv` are saved in `$OUT_DIR/paper/`. The experiment configurations are defined in [`experiments.py`](traffic_spillovers/experiments.py).
