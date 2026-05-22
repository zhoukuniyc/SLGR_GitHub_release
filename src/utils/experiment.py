from __future__ import annotations

from pathlib import Path


DEFAULT_TRAIN_SEEDS = [42, 1337, 2025, 3407, 6666]


def resolve_experiment_name(config: dict) -> str:
    base_name = str(config["experiment_name"])
    seed = int(config["train"]["seed"])

    if "{seed}" in base_name:
        return base_name.format(seed=seed)

    seed_suffix = f"_seed{seed}"
    if base_name.endswith(seed_suffix):
        return base_name
    return f"{base_name}{seed_suffix}"


def resolve_run_dir(config: dict) -> Path:
    return Path(config["output_root"]) / resolve_experiment_name(config)


def resolve_test_dir(config: dict, mode: str, output_root: str | Path = "outputs/tests") -> Path:
    return Path(output_root) / f"{resolve_experiment_name(config)}_{mode}"
