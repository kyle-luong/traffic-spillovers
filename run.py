"""Graph learning for counterfactual estimation of traffic accident spillovers.

    python run.py prepare   --out outputs/runA
    python run.py event     --out outputs/runA
    python run.py main      --out outputs/runA --device cuda
    python run.py benchmark --out outputs/runA --device cuda
    python run.py graph-ablation --task 3 --out outputs/runA --device cuda
    python run.py report    --out outputs/runA
    python run.py smoke     --out outputs/smoke     # every stage's first arm, on mock tables
    python run.py stages                             # stage, Slurm shape, arm count

The experiments live in `traffic_spillovers/experiments.py`; this only dispatches.
"""

import argparse
from pathlib import Path

from traffic_spillovers import experiments


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=[*experiments.STAGES, "smoke", "stages"])
    parser.add_argument("--out", type=Path, default=Path("outputs/run"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--task", type=int, default=0, help="array index into the stage's arms")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.stage == "stages":
        for stage, (_, shape, arms) in experiments.STAGES.items():
            print(f"{stage}\t{shape}\t{len(arms)}")
    elif args.stage == "smoke":
        experiments.smoke(args.out, args.device)
    else:
        experiments.run(args.stage, args.task, args.out, args.data_dir, args.device)


if __name__ == "__main__":
    main()
