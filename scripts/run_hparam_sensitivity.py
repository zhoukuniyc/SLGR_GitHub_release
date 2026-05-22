#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "ISIC2019/EfficientNet-V2-S hyperparameter sensitivity run. "
            "Defaults are split-validation focused."
        )
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[23], help="Seeds for the sensitivity table.")
    parser.add_argument("--output-dir", default="outputs/aggregates/hparam_sensitivity_effv2s")
    parser.add_argument("--experiment-tag", default="hparam_sensitivity")
    parser.add_argument("--graph-soft-path", default="outputs/aggregates/slgr_random8_v1/isic2019/efficientnet_v2_s/label_graph_from_cbce_split/graph_soft.csv")
    parser.add_argument("--graph-logit-path", default="outputs/aggregates/slgr_random8_v1/isic2019/efficientnet_v2_s/label_graph_from_cbce_split/graph_logit.csv")
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.02, 0.05, 0.08])
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.002, 0.0042, 0.008])
    parser.add_argument("--taus", nargs="+", type=float, default=[1.6, 2.4, 3.2])
    parser.add_argument("--eval-official", action="store_true", help="Also evaluate official_test after split evaluation.")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", action="store_false", dest="skip_existing")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=None, help="Optional smaller epoch budget for quick sensitivity checks.")
    parser.add_argument("--lr", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    commands: list[dict[str, object]] = []

    check_graph(args.graph_soft_path)
    check_graph(args.graph_logit_path)

    variants = build_variants(args)
    for variant in variants:
        for seed in args.seeds:
            run_variant(args, variant, seed, commands)

    pd.DataFrame(commands).to_csv(output_dir / "commands.csv", index=False)
    (output_dir / "commands.sh").write_text(format_commands(commands), encoding="utf-8")
    if not args.dry_run:
        aggregate(args, variants, output_dir)
    print(f"Wrote sensitivity output: {output_dir}")


def check_graph(path: str) -> None:
    full = PROJECT_ROOT / path
    if not full.exists():
        raise FileNotFoundError(f"Missing graph file: {full}")


def build_variants(args: argparse.Namespace) -> list[dict[str, object]]:
    variants: list[dict[str, object]] = []
    for alpha in args.alphas:
        variants.append(
            {
                "family": "alpha",
                "method": "graph_soft",
                "name": f"gs_alpha_{fmt(alpha)}",
                "value": alpha,
                "overrides": [
                    "loss.name=graph_soft",
                    "loss.class_weighting=effective_num",
                    "loss.effective_num_beta=0.9999",
                    f"loss.graph_soft_path={PROJECT_ROOT / args.graph_soft_path}",
                    f"loss.graph_soft_alpha={alpha}",
                    f"loss.graph_soft_end_alpha={max(alpha * 0.1, 0.001)}",
                    "loss.graph_soft_decay_start_epoch=1",
                    "loss.graph_soft_decay_epochs=12",
                    "loss.graph_soft_gate=margin",
                    "loss.graph_soft_gate_gamma=2.2",
                    "loss.graph_soft_gate_floor=0.02",
                    "loss.graph_soft_gate_threshold=0.20",
                ],
            }
        )
    for value in args.lambdas:
        variants.append(
            {
                "family": "lambda",
                "method": "graph_logit",
                "name": f"gl_lambda_{fmt(value)}",
                "value": value,
                "overrides": graph_logit_overrides(args, lambda_value=value, tau_value=2.4),
            }
        )
    for value in args.taus:
        variants.append(
            {
                "family": "tau",
                "method": "graph_logit",
                "name": f"gl_tau_{fmt(value)}",
                "value": value,
                "overrides": graph_logit_overrides(args, lambda_value=0.0042, tau_value=value),
            }
        )
    return variants


def graph_logit_overrides(args: argparse.Namespace, lambda_value: float, tau_value: float) -> list[str]:
    return [
        "loss.name=graph_logit",
        "loss.class_weighting=effective_num",
        "loss.effective_num_beta=0.9999",
        f"loss.graph_logit_path={PROJECT_ROOT / args.graph_logit_path}",
        f"loss.graph_logit_lambda={lambda_value}",
        f"loss.graph_logit_tau={tau_value}",
        "loss.graph_logit_warmup_epochs=9",
        "loss.graph_logit_ramp_epochs=16",
        "loss.graph_logit_gate=margin",
        "loss.graph_logit_gate_gamma=2.0",
        "loss.graph_logit_gate_threshold=0.14",
        "loss.graph_logit_class_scaling=inherit",
        "loss.graph_logit_class_scaling_power=0.25",
        "loss.graph_logit_target_anchor=0.92",
        "loss.graph_logit_preserve_target=true",
        "loss.graph_logit_neighbor_only=true",
    ]


def run_variant(args: argparse.Namespace, variant: dict[str, object], seed: int, commands: list[dict[str, object]]) -> None:
    experiment_name = f"isic2019_efficientnet_v2_s_{variant['name']}_{args.experiment_tag}_seed{seed}"
    base_overrides = [
        f"experiment_name={experiment_name}",
        f"train.seed={seed}",
        f"dataset.batch_size={args.batch_size}",
        f"dataset.val_batch_size={args.val_batch_size}",
        f"dataset.num_workers={args.num_workers}",
        *variant["overrides"],
    ]
    if args.epochs is not None:
        base_overrides.append(f"train.epochs={args.epochs}")
    if args.lr is not None:
        base_overrides.append(f"optimizer.lr={args.lr}")

    config = "configs/experiment/isic2019_efficientnet_v2_s_ce.yaml"
    train_cmd = [sys.executable, "scripts/train.py", "--config", config, "--set", *base_overrides]
    run_dir = PROJECT_ROOT / "outputs" / "runs" / experiment_name
    run_command(args, train_cmd, run_dir / "best.pt", commands, variant, seed, "train")

    for mode in ["split", *([] if not args.eval_official else ["official_test"])]:
        eval_cmd = [sys.executable, "scripts/evaluate.py", "--config", config, "--mode", mode, "--set", *base_overrides]
        metrics_path = PROJECT_ROOT / "outputs" / "tests" / f"{experiment_name}_{mode}" / "metrics.json"
        run_command(args, eval_cmd, metrics_path, commands, variant, seed, f"eval:{mode}")


def run_command(
    args: argparse.Namespace,
    command: list[str],
    skip_path: Path,
    commands: list[dict[str, object]],
    variant: dict[str, object],
    seed: int,
    stage: str,
) -> None:
    commands.append(
        {
            "family": variant["family"],
            "method": variant["method"],
            "variant": variant["name"],
            "value": variant["value"],
            "seed": seed,
            "stage": stage,
            "command": shlex.join(command),
        }
    )
    if args.dry_run:
        print(shlex.join(command))
        return
    if args.skip_existing and skip_path.exists():
        print(f"[skip] {stage} {variant['name']} seed{seed}: {skip_path}")
        return
    print(shlex.join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def aggregate(args: argparse.Namespace, variants: list[dict[str, object]], output_dir: Path) -> None:
    rows = []
    for variant in variants:
        for seed in args.seeds:
            exp = f"isic2019_efficientnet_v2_s_{variant['name']}_{args.experiment_tag}_seed{seed}"
            for mode in ["split", *([] if not args.eval_official else ["official_test"])]:
                path = PROJECT_ROOT / "outputs" / "tests" / f"{exp}_{mode}" / "metrics.json"
                if not path.exists():
                    continue
                metrics = json.loads(path.read_text())
                rows.append(
                    {
                        "family": variant["family"],
                        "method": variant["method"],
                        "variant": variant["name"],
                        "value": variant["value"],
                        "seed": seed,
                        "mode": mode,
                        "balanced_accuracy": metrics.get("balanced_accuracy"),
                        "macro_f1": metrics.get("macro_f1"),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "metrics_per_run.csv", index=False)
    if not frame.empty:
        summary = (
            frame.groupby(["family", "method", "variant", "value", "mode"], dropna=False)["balanced_accuracy"]
            .agg(["mean", "std", "min", "max", "count"])
            .reset_index()
            .sort_values(["family", "method", "mode", "value"])
        )
        summary.to_csv(output_dir / "balanced_accuracy_summary.csv", index=False)


def format_commands(rows: list[dict[str, object]]) -> str:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for row in rows:
        lines.append(f"# {row['variant']} / seed{row['seed']} / {row['stage']}")
        lines.append(str(row["command"]))
        lines.append("")
    return "\n".join(lines)


def fmt(value: float) -> str:
    return str(value).replace(".", "p")


if __name__ == "__main__":
    main()
