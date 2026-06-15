"""One-shot demo: train, then evaluate, writing all artifacts to ``--out``.

    python -m taskrank.pipeline.demo            # defaults
    python -m taskrank.pipeline.demo --config configs/default.yaml
"""
from __future__ import annotations

import argparse

from taskrank.pipeline.evaluate import run_evaluation
from taskrank.pipeline.train import run_training


def main() -> None:
    ap = argparse.ArgumentParser(description="Train + evaluate TaskRank end to end.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    print("=" * 72)
    print("TaskRank demo, multi-objective marketplace ranking")
    print("=" * 72)
    run_training(args.config, args.out)
    run_evaluation(args.config, args.out, args.out, make_plots=not args.no_plots)
    print(f"\nDone. Artifacts, report and plots written to ./{args.out}/")


if __name__ == "__main__":
    main()
