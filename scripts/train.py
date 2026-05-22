#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine import Trainer
from src.utils.config import apply_overrides, dump_config, load_config, resolve_project_paths
from src.utils.experiment import resolve_experiment_name, resolve_run_dir
from src.utils.io import ensure_dir
from src.utils.logger import setup_logger
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a baseline skin lesion classifier.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--set", nargs="*", default=None, help="Optional dotted-key overrides, e.g. model.name=convnext_tiny")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args.set)
    config = resolve_project_paths(config, PROJECT_ROOT)
    resolved_experiment_name = resolve_experiment_name(config)
    config["resolved_experiment_name"] = resolved_experiment_name

    seed_everything(int(config["train"]["seed"]), deterministic=bool(config["train"].get("deterministic", False)))

    run_dir = ensure_dir(resolve_run_dir(config))
    logger = setup_logger(f"train.{resolved_experiment_name}", run_dir / "train.log")

    dump_config(config, run_dir / "config_resolved.yaml")
    logger.info("Starting experiment: %s", resolved_experiment_name)
    logger.info("Run directory: %s", run_dir)

    trainer = Trainer(config=config, logger=logger)
    trainer.fit()

    logger.info("Finished training. Best checkpoint saved to %s", run_dir / "best.pt")


if __name__ == "__main__":
    main()
