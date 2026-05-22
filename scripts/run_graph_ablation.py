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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.losses.graph_utils import confusion_to_adjacency, prepare_label_graph
from src.utils.constants import ISIC2019_CLASS_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Graph-construction sensitivity analysis: graph source, top-k, and identity weight. "
            "Defaults target ISIC2019/EfficientNet-V2-S and split validation."
        )
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[23], help="Use 1-3 seeds for this ablation.")
    parser.add_argument("--methods", nargs="+", choices=["graph_soft", "graph_logit", "slgr"], default=["slgr"])
    parser.add_argument("--output-dir", default="outputs/aggregates/graph_sensitivity_effv2s")
    parser.add_argument("--experiment-tag", default="graph_sensitivity")
    parser.add_argument("--eval-official", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", action="store_false", dest="skip_existing")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--ce-confusion-dir",
        default="outputs/runs",
        help="Root containing isic2019_efficientnet_v2_s_ce_* run directories.",
    )
    parser.add_argument(
        "--cbce-confusion-dir",
        default="outputs/runs",
        help="Root containing isic2019_efficientnet_v2_s_class_balanced_ce_* run directories.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    graph_root = output_dir / "graphs"
    graph_root.mkdir(parents=True, exist_ok=True)
    commands: list[dict[str, object]] = []

    variants = build_graph_variants(args, graph_root)
    for variant in variants:
        for method in args.methods:
            for seed in args.seeds:
                run_variant(args, variant, method, seed, commands)

    pd.DataFrame(commands).to_csv(output_dir / "commands.csv", index=False)
    (output_dir / "commands.sh").write_text(format_commands(commands), encoding="utf-8")
    if not args.dry_run:
        aggregate(args, variants, output_dir)
    print(f"Wrote graph ablation output: {output_dir}")


def build_graph_variants(args: argparse.Namespace, graph_root: Path) -> list[dict[str, object]]:
    # Compact defaults directly map to reviewer requests without exploding the training matrix.
    specs = [
        {"name": "cbce_topk2_id094", "source": "cbce", "topk": 2, "soft_identity": 0.94, "logit_identity": 0.92, "power": 2.1},
        {"name": "ce_topk2_id094", "source": "ce", "topk": 2, "soft_identity": 0.94, "logit_identity": 0.92, "power": 2.1},
        {"name": "cbce_topk1_id094", "source": "cbce", "topk": 1, "soft_identity": 0.94, "logit_identity": 0.92, "power": 2.1},
        {"name": "cbce_topk3_id094", "source": "cbce", "topk": 3, "soft_identity": 0.94, "logit_identity": 0.92, "power": 2.1},
        {"name": "cbce_topk2_id088", "source": "cbce", "topk": 2, "soft_identity": 0.88, "logit_identity": 0.88, "power": 2.1},
        {"name": "cbce_topk2_id098", "source": "cbce", "topk": 2, "soft_identity": 0.98, "logit_identity": 0.98, "power": 2.1},
    ]
    variants = []
    for spec in specs:
        confusions = confusion_paths(args, spec["source"])
        if not confusions:
            raise FileNotFoundError(f"No confusion files found for graph source={spec['source']}.")
        variant_dir = graph_root / spec["name"]
        soft_path, logit_path = write_graph_variant(spec, confusions, variant_dir)
        variants.append({**spec, "graph_soft_path": soft_path, "graph_logit_path": logit_path, "num_confusions": len(confusions)})
    return variants


def confusion_paths(args: argparse.Namespace, source: str) -> list[Path]:
    root = PROJECT_ROOT / (args.cbce_confusion_dir if source == "cbce" else args.ce_confusion_dir)
    method = "class_balanced_ce" if source == "cbce" else "ce"
    paths = sorted(root.glob(f"isic2019_efficientnet_v2_s_{method}_slgr_random8_v1_seed*/val_confusion_best.csv"))
    if paths:
        return paths
    # Fallback for older experiment tags, still scoped to the requested source and backbone.
    return sorted(root.glob(f"isic2019_efficientnet_v2_s_{method}_*/val_confusion_best.csv"))


def write_graph_variant(spec: dict[str, object], confusion_paths: list[Path], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(ISIC2019_CLASS_NAMES)
    frames = [pd.read_csv(path, index_col=0).loc[class_names, class_names].astype(float) for path in confusion_paths]
    average_confusion = sum(frames) / len(frames)
    adjacency = confusion_to_adjacency(average_confusion.to_numpy(dtype=float), direction_mix=0.0)

    soft = prepare_label_graph(
        adjacency,
        {
            "graph_topk": int(spec["topk"]),
            "graph_identity_weight": float(spec["soft_identity"]),
            "graph_power": float(spec["power"]),
        },
    )
    logit = prepare_label_graph(
        adjacency,
        {
            "graph_topk": int(spec["topk"]),
            "graph_identity_weight": float(spec["logit_identity"]),
            "graph_power": float(spec["power"]),
        },
    )
    average_confusion.to_csv(output_dir / "average_confusion.csv")
    pd.DataFrame(soft, index=class_names, columns=class_names).to_csv(output_dir / "graph_soft.csv")
    pd.DataFrame(logit, index=class_names, columns=class_names).to_csv(output_dir / "graph_logit.csv")
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                **spec,
                "num_confusions": len(confusion_paths),
                "confusion_csvs": [str(path) for path in confusion_paths],
                "graph_soft_csv": str(output_dir / "graph_soft.csv"),
                "graph_logit_csv": str(output_dir / "graph_logit.csv"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_dir / "graph_soft.csv", output_dir / "graph_logit.csv"


def run_variant(
    args: argparse.Namespace,
    variant: dict[str, object],
    method: str,
    seed: int,
    commands: list[dict[str, object]],
) -> None:
    experiment_name = f"isic2019_efficientnet_v2_s_{method}_{variant['name']}_{args.experiment_tag}_seed{seed}"
    overrides = [
        f"experiment_name={experiment_name}",
        f"train.seed={seed}",
        f"dataset.batch_size={args.batch_size}",
        f"dataset.val_batch_size={args.val_batch_size}",
        f"dataset.num_workers={args.num_workers}",
        *method_overrides(method, variant),
    ]
    if args.epochs is not None:
        overrides.append(f"train.epochs={args.epochs}")
    if args.lr is not None:
        overrides.append(f"optimizer.lr={args.lr}")

    config = "configs/experiment/isic2019_efficientnet_v2_s_ce.yaml"
    train_cmd = [sys.executable, "scripts/train.py", "--config", config, "--set", *overrides]
    run_command(
        args,
        train_cmd,
        PROJECT_ROOT / "outputs" / "runs" / experiment_name / "best.pt",
        commands,
        variant,
        method,
        seed,
        "train",
    )
    for mode in ["split", *([] if not args.eval_official else ["official_test"])]:
        eval_cmd = [sys.executable, "scripts/evaluate.py", "--config", config, "--mode", mode, "--set", *overrides]
        run_command(
            args,
            eval_cmd,
            PROJECT_ROOT / "outputs" / "tests" / f"{experiment_name}_{mode}" / "metrics.json",
            commands,
            variant,
            method,
            seed,
            f"eval:{mode}",
        )


def method_overrides(method: str, variant: dict[str, object]) -> list[str]:
    common = [
        "loss.class_weighting=effective_num",
        "loss.effective_num_beta=0.9999",
    ]
    if method == "graph_soft":
        return [
            "loss.name=graph_soft",
            *common,
            f"loss.graph_soft_path={variant['graph_soft_path']}",
            "loss.graph_soft_alpha=0.050",
            "loss.graph_soft_end_alpha=0.005",
            "loss.graph_soft_decay_start_epoch=1",
            "loss.graph_soft_decay_epochs=16",
            "loss.graph_soft_gate=margin",
            "loss.graph_soft_gate_gamma=2.2",
            "loss.graph_soft_gate_floor=0.02",
            "loss.graph_soft_gate_threshold=0.20",
        ]
    if method == "graph_logit":
        return [
            "loss.name=graph_logit",
            *common,
            f"loss.graph_logit_path={variant['graph_logit_path']}",
            "loss.graph_logit_lambda=0.0042",
            "loss.graph_logit_tau=2.4",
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
    if method == "slgr":
        return [
            "loss.name=slgr",
            *common,
            f"loss.graph_soft_path={variant['graph_soft_path']}",
            f"loss.graph_logit_path={variant['graph_logit_path']}",
            "loss.graph_soft_alpha=0.028",
            "loss.graph_soft_end_alpha=0.003",
            "loss.graph_soft_decay_start_epoch=1",
            "loss.graph_soft_decay_epochs=8",
            "loss.graph_soft_gate=margin",
            "loss.graph_soft_gate_gamma=2.4",
            "loss.graph_soft_gate_floor=0.01",
            "loss.graph_soft_gate_threshold=0.20",
            "loss.graph_logit_lambda=0.0048",
            "loss.graph_logit_tau=2.4",
            "loss.graph_logit_warmup_epochs=9",
            "loss.graph_logit_ramp_epochs=14",
            "loss.graph_logit_gate=margin",
            "loss.graph_logit_gate_gamma=2.2",
            "loss.graph_logit_gate_threshold=0.14",
            "loss.graph_logit_class_scaling=inherit",
            "loss.graph_logit_class_scaling_power=0.25",
            "loss.graph_logit_target_anchor=0.92",
            "loss.graph_logit_preserve_target=true",
            "loss.graph_logit_neighbor_only=true",
            "loss.graph_logit_soft_coord_strength=0.05",
        ]
    raise ValueError(method)


def run_command(
    args: argparse.Namespace,
    command: list[str],
    skip_path: Path,
    commands: list[dict[str, object]],
    variant: dict[str, object],
    method: str,
    seed: int,
    stage: str,
) -> None:
    commands.append(
        {
            "variant": variant["name"],
            "source": variant["source"],
            "topk": variant["topk"],
            "soft_identity": variant["soft_identity"],
            "logit_identity": variant["logit_identity"],
            "method": method,
            "seed": seed,
            "stage": stage,
            "command": shlex.join(command),
        }
    )
    if args.dry_run:
        print(shlex.join(command))
        return
    if args.skip_existing and skip_path.exists():
        print(f"[skip] {stage} {variant['name']} {method} seed{seed}: {skip_path}")
        return
    print(shlex.join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def aggregate(args: argparse.Namespace, variants: list[dict[str, object]], output_dir: Path) -> None:
    rows = []
    for variant in variants:
        for method in args.methods:
            for seed in args.seeds:
                exp = f"isic2019_efficientnet_v2_s_{method}_{variant['name']}_{args.experiment_tag}_seed{seed}"
                for mode in ["split", *([] if not args.eval_official else ["official_test"])]:
                    path = PROJECT_ROOT / "outputs" / "tests" / f"{exp}_{mode}" / "metrics.json"
                    if not path.exists():
                        continue
                    metrics = json.loads(path.read_text())
                    rows.append(
                        {
                            "variant": variant["name"],
                            "source": variant["source"],
                            "topk": variant["topk"],
                            "soft_identity": variant["soft_identity"],
                            "logit_identity": variant["logit_identity"],
                            "method": method,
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
            frame.groupby(["variant", "source", "topk", "soft_identity", "logit_identity", "method", "mode"], dropna=False)[
                "balanced_accuracy"
            ]
            .agg(["mean", "std", "min", "max", "count"])
            .reset_index()
            .sort_values(["method", "mode", "variant"])
        )
        summary.to_csv(output_dir / "balanced_accuracy_summary.csv", index=False)


def format_commands(rows: list[dict[str, object]]) -> str:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for row in rows:
        lines.append(f"# {row['variant']} / {row['method']} / seed{row['seed']} / {row['stage']}")
        lines.append(str(row["command"]))
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
