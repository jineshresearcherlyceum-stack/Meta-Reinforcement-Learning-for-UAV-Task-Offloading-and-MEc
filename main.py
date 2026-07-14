"""
main.py
=======
Root Orchestrator Driver Script.

Usage
-----
```bash
python main.py --mode train
python main.py --mode test --checkpoint outputs/checkpoints/meta_iter_250.pt
python main.py --mode ablation
```
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path




def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Dynamic MetaRL UAV MEC Framework — Root Entry Point"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "test", "ablation"],
        help="Execution mode: train, test, or ablation",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the master config file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Path to meta-model weights file (required in test mode)",
    )
    parser.add_argument(
        "--meta-iterations",
        type=int,
        default=None,
        help="Override meta_iterations (train/ablation modes)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of evaluation episodes (test mode)",
    )
    parser.add_argument(
        "--skip-adaptation",
        action="store_true",
        help="Evaluate meta-policy directly without fine-tuning (test mode)",
    )
    return parser.parse_args()


def main() -> None:
    """Main route handler directing to individual script modules."""
    args = parse_args()

    if args.mode == "train":
        from scripts.train import main as run_train

        sys.argv = [sys.argv[0], "--config", args.config]
        if args.meta_iterations is not None:
            sys.argv.extend(["--meta-iterations", str(args.meta_iterations)])
        run_train()

    elif args.mode == "test":
        if not args.checkpoint:
            print("Error: --checkpoint is required in test mode.")
            sys.exit(1)
        from scripts.test import main as run_test

        sys.argv = [sys.argv[0], "--config", args.config, "--checkpoint", args.checkpoint]
        if args.episodes is not None:
            sys.argv.extend(["--episodes", str(args.episodes)])
        if args.skip_adaptation:
            sys.argv.append("--skip-adaptation")
        run_test()

    elif args.mode == "ablation":
        from scripts.run_ablation import main as run_ablation

        sys.argv = [sys.argv[0], "--config", args.config]
        if args.meta_iterations is not None:
            sys.argv.extend(["--meta-iterations", str(args.meta_iterations)])
        run_ablation()


if __name__ == "__main__":
    main()
