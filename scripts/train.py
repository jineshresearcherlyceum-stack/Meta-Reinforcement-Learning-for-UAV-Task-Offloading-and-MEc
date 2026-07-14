"""
scripts/train.py
================
MetaRL Training Script.

Usage
-----
```bash
python scripts/train.py --config configs/config.yaml
python main.py --mode train
```
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.config_loader import load_config
from utils.logger import setup_logging
from utils.visualization import plot_learning_curve
from trainer.meta_train import MetaTrainer

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="MetaRL UAV-MEC Training Script")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the master config file",
    )
    parser.add_argument(
        "--meta-iterations",
        type=int,
        default=None,
        help="Override meta_iterations from config (useful for quick tests)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=5,
        help="Random seed for reproducibility",
    )
    return parser.parse_args()


def main() -> None:
    """Main training configuration and execution."""
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}")
        sys.exit(1)

    config = load_config(config_path)

    if args.meta_iterations is not None:
        config.setdefault("meta_learning", {})["meta_iterations"] = args.meta_iterations

    if args.seed is not None:
        config.setdefault("environment", {})["seed"] = args.seed
        config.setdefault("project", {})["seed"] = args.seed

    log_config = config.get("logging", {})
    outputs_dir = Path(config.get("paths", {}).get("outputs", "outputs"))
    setup_logging(
        level=log_config.get("level", "INFO"),
        log_file=outputs_dir / "logs" / "train.log",
        console_output=log_config.get("console", True),
    )

    logger.info("Initializing UAV-MEC Meta-RL training process...")

    save_dir = Path(config.get("paths", {}).get("checkpoints", "outputs/checkpoints"))
    csv_dir = Path(config.get("paths", {}).get("csv", "outputs/csv"))
    plots_dir = Path(config.get("paths", {}).get("plots", "outputs/plots"))
    csv_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    trainer = MetaTrainer(config=config, save_dir=save_dir)
    trainer.setup()
    trainer.train()

    rewards = trainer.metrics.history.get("avg_reward", [])
    if rewards:
        plot_learning_curve(
            rewards_history=rewards,
            save_path=plots_dir / "meta_train_reward_curve.png",
        )

    logger.info("Training complete. Checkpoints: %s", save_dir)


if __name__ == "__main__":
    main()
