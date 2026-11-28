"""Graph learning for counterfactual estimation of traffic accident spillovers.

python run.py STAGE [--task N] [--out DIR] [--data-dir DIR] [--device cpu|cuda]
python run.py smoke --out DIR    # every stage's first arm on mock tables
python run.py pending --out DIR  # stage, Slurm shape, arms, tasks not complete there
"""

import argparse
from pathlib import Path

from traffic_spillovers import experiments


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=[*experiments.STAGES, "smoke", "pending"])
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--task", type=int, default=0, help="array index into the stage's arms")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.stage == "pending":
        for stage, tasks in experiments.pending(args.out).items():
            _, shape, arms = experiments.STAGES[stage]
            print(f"{stage}\t{shape}\t{len(arms)}\t{','.join(map(str, tasks)) or '-'}")
    elif args.stage == "smoke":
        experiments.smoke(args.out, args.device)
    else:
        experiments.run(args.stage, args.task, args.out, args.data_dir, args.device)


if __name__ == "__main__":
    main()
