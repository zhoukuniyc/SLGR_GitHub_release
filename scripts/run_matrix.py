#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.losses.graph_utils import confusion_to_adjacency, prepare_label_graph
from src.utils.constants import ISIC2018_CLASS_NAMES, ISIC2019_CLASS_NAMES

RANDOM8_SEEDS = (23, 89, 314, 512, 777, 2025, 4096, 6666)
BACKBONES = ("resnet50", "efficientnet_v2_s", "convnext_tiny")
DATASETS = ("isic2018", "isic2019")
METHODS = ("ce", "label_smoothing_ce", "focal_ce", "class_balanced_ce", "graph_soft", "graph_logit", "slgr")
GRAPH_METHODS = {"graph_soft", "graph_logit", "slgr"}
BPF_METHOD_TO_FINAL_METHOD = {
    "graph_soft_affine": "graph_soft",
    "graph_logit_affine": "graph_logit",
    "slgr_bpf": "slgr",
}
BPF_FINAL_LABELS = {
    "graph_soft": "CE + Graph-Soft + validation-fitted BPF",
    "graph_logit": "CE + Graph-Logit + validation-fitted BPF",
    "slgr": "CE + SLGR + validation-fitted BPF",
}


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    tag: str
    overrides: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leakage-safe SLGR matrix runner.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["isic2018", "isic2019"])
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=["efficientnet_v2_s", "convnext_tiny"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(RANDOM8_SEEDS))
    parser.add_argument("--mode", choices=["train", "test", "train_test"], default="train_test")
    parser.add_argument("--test-modes", nargs="+", choices=["split", "official_test"], default=["split", "official_test"])
    parser.add_argument("--experiment-tag-base", default="slgr_random8_v1")
    parser.add_argument("--output-dir", default="outputs/aggregates/slgr_random8_v1")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--val-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--deterministic", action="store_true", help="Enable deterministic training settings for repeatability checks.")
    parser.add_argument("--disable-amp", action="store_true", help="Disable AMP; useful with --deterministic for stricter repeatability.")
    parser.add_argument("--cb-effective-num-beta", type=float, default=0.999)
    parser.add_argument("--graph-effective-num-beta", type=float, default=0.9999)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--bpf-iterations", type=int, default=6000)
    parser.add_argument("--skip-final-bpf", action="store_true", help="Skip validation-fitted BPF and final BPF official summary.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = PROJECT_ROOT / args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    command_rows: list[dict[str, object]] = []
    status_rows: list[dict[str, object]] = []

    for dataset in args.datasets:
        for backbone in args.backbones:
            item_dir = output_root / dataset / backbone
            item_dir.mkdir(parents=True, exist_ok=True)
            try:
                run_item(args, dataset, backbone, item_dir, command_rows, status_rows)
            except Exception as exc:
                status_rows.append({"dataset": dataset, "backbone": backbone, "method": "__item__", "status": "failed", "detail": str(exc)})
                if not args.continue_on_error:
                    write_status(output_root, status_rows)
                    raise
            write_status(output_root, status_rows)

    write_commands(output_root / "commands.sh", command_rows)
    write_status(output_root, status_rows)
    if not args.dry_run:
        aggregate_final_all(output_root)
    print(f"Wrote aggregate root: {output_root}")


def run_item(args: argparse.Namespace, dataset: str, backbone: str, item_dir: Path, command_rows: list[dict[str, object]], status_rows: list[dict[str, object]]) -> None:
    methods = list(dict.fromkeys(args.methods))
    if GRAPH_METHODS.intersection(methods) and "class_balanced_ce" not in methods:
        methods.insert(0, "class_balanced_ce")
    if should_run_final_bpf(args, methods):
        for required_mode in ("split", "official_test"):
            if required_mode not in args.test_modes:
                args.test_modes.append(required_mode)

    graph_paths: tuple[Path, Path] | None = None
    if GRAPH_METHODS.intersection(methods):
        graph_paths = prepare_graph_paths(args, dataset, backbone, item_dir, command_rows, status_rows)

    for method in methods:
        variant = build_variant(args, dataset, method, graph_paths)
        for seed in args.seeds:
            experiment_name = experiment_id(args, dataset, backbone, variant.tag, seed)
            base_overrides = [
                f"experiment_name={experiment_name}",
                f"train.seed={seed}",
                *variant.overrides,
                *resource_overrides(args),
            ]
            run_and_eval(
                args,
                dataset,
                backbone,
                method,
                seed,
                variant.label,
                base_overrides,
                command_rows,
                status_rows,
                test_modes=test_modes_for_method(args, method, methods),
            )

    run_final_bpf(args, dataset, backbone, item_dir, methods, command_rows, status_rows)
    if not args.dry_run:
        write_final_item(args, dataset, backbone, item_dir, methods)


def prepare_graph_paths(args: argparse.Namespace, dataset: str, backbone: str, item_dir: Path, command_rows: list[dict[str, object]], status_rows: list[dict[str, object]]) -> tuple[Path, Path]:
    graph_dir = item_dir / "label_graph_from_cbce_split"
    graph_dir.mkdir(parents=True, exist_ok=True)
    average_confusion = graph_dir / "average_confusion.csv"
    soft_path = graph_dir / "graph_soft.csv"
    logit_path = graph_dir / "graph_logit.csv"
    if soft_path.exists() and logit_path.exists():
        return soft_path, logit_path
    if args.dry_run:
        return soft_path, logit_path

    if average_confusion.exists():
        write_branch_graphs(dataset, average_confusion, soft_path, logit_path)
        return soft_path, logit_path

    if args.mode == "test":
        raise FileNotFoundError(f"Missing graph source for test-only mode: {average_confusion}")

    # Train/evaluate CB-CE on split only to build the label graph. No official-test labels are used here.
    variant = build_variant(args, dataset, "class_balanced_ce", None)
    for seed in args.seeds:
        experiment_name = experiment_id(args, dataset, backbone, variant.tag, seed)
        overrides = [f"experiment_name={experiment_name}", f"train.seed={seed}", *variant.overrides, *resource_overrides(args)]
        run_and_eval(args, dataset, backbone, "class_balanced_ce", seed, variant.label, overrides, command_rows, status_rows, test_modes=["split"])

    confusion_paths = [
        PROJECT_ROOT / "outputs" / "runs" / experiment_id(args, dataset, backbone, variant.tag, seed) / "val_confusion_best.csv"
        for seed in args.seeds
    ]
    missing = [str(path) for path in confusion_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing validation confusion files: " + ", ".join(missing[:5]))
    average_confusion_from_files(dataset, confusion_paths).to_csv(average_confusion)
    write_branch_graphs(dataset, average_confusion, soft_path, logit_path)
    return soft_path, logit_path


def build_variant(args: argparse.Namespace, dataset: str, method: str, graph_paths: tuple[Path, Path] | None) -> Variant:
    if method == "ce":
        return Variant("ce", "CE", "ce", ("loss.name=ce", "loss.class_weighting=none"))
    if method == "label_smoothing_ce":
        return Variant(
            "label_smoothing_ce",
            "CE + uniform label smoothing",
            "label_smoothing_ce",
            (
                "loss.name=ce",
                "loss.class_weighting=none",
                f"loss.label_smoothing={args.label_smoothing}",
            ),
        )
    if method == "focal_ce":
        return Variant(
            "focal_ce",
            "CE + focal",
            "focal_ce",
            (
                "loss.name=focal",
                "loss.class_weighting=none",
                "loss.label_smoothing=0.0",
                f"loss.focal_gamma={args.focal_gamma}",
            ),
        )
    if method == "class_balanced_ce":
        return Variant(
            "class_balanced_ce",
            "CE + class-balanced CE",
            "class_balanced_ce",
            ("loss.name=ce", "loss.class_weighting=effective_num", f"loss.effective_num_beta={args.cb_effective_num_beta}"),
        )
    if graph_paths is None:
        raise ValueError(f"Graph paths are required for method={method}")
    soft_path, logit_path = graph_paths
    soft_mult = class_multiplier(dataset, "MEL:0.82,NV:0.44,BCC:0.16,AK:0.30,AKIEC:0.30,BKL:0.72,DF:0.12,VASC:0.38,SCC:0.22")
    logit_mult = class_multiplier(dataset, "MEL:0.80,NV:0.44,BCC:0.16,AK:1.02,AKIEC:1.02,BKL:0.96,DF:0.24,VASC:1.10,SCC:1.24")
    common = (
        "loss.class_weighting=effective_num",
        f"loss.effective_num_beta={args.graph_effective_num_beta}",
        "loss.graph_soft_class_multipliers_normalize=false",
        "loss.graph_logit_class_multipliers_normalize=false",
    )
    if method == "graph_soft":
        return Variant(
            "graph_soft",
            "CE + Graph-Soft",
            "graph_soft",
            (
                "loss.name=graph_soft",
                *common,
                f"loss.graph_soft_path={soft_path}",
                "loss.graph_soft_alpha=0.050",
                "loss.graph_soft_end_alpha=0.005",
                "loss.graph_soft_decay_start_epoch=1",
                "loss.graph_soft_decay_epochs=16",
                "loss.graph_soft_gate=margin",
                "loss.graph_soft_gate_gamma=2.2",
                "loss.graph_soft_gate_floor=0.02",
                "loss.graph_soft_gate_threshold=0.20",
                f"loss.graph_soft_class_multipliers={soft_mult}",
            ),
        )
    if method == "graph_logit":
        return Variant(
            "graph_logit",
            "CE + Graph-Logit",
            "graph_logit",
            (
                "loss.name=graph_logit",
                *common,
                f"loss.graph_logit_path={logit_path}",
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
                f"loss.graph_logit_class_multipliers={logit_mult}",
            ),
        )
    if method == "slgr":
        slgr_soft = class_multiplier(dataset, "MEL:0.80,NV:0.42,BCC:0.24,AK:0.22,AKIEC:0.22,BKL:0.58,DF:0.12,VASC:0.32,SCC:0.18")
        slgr_logit = class_multiplier(dataset, "MEL:0.78,NV:0.42,BCC:0.18,AK:1.08,AKIEC:1.08,BKL:1.00,DF:0.26,VASC:1.16,SCC:1.30")
        return Variant(
            "slgr",
            "CE + SLGR",
            "slgr",
            (
                "loss.name=slgr",
                *common,
                f"loss.graph_soft_path={soft_path}",
                f"loss.graph_logit_path={logit_path}",
                "loss.graph_soft_alpha=0.028",
                "loss.graph_soft_end_alpha=0.003",
                "loss.graph_soft_decay_start_epoch=1",
                "loss.graph_soft_decay_epochs=8",
                "loss.graph_soft_gate=margin",
                "loss.graph_soft_gate_gamma=2.4",
                "loss.graph_soft_gate_floor=0.01",
                "loss.graph_soft_gate_threshold=0.20",
                f"loss.graph_soft_class_multipliers={slgr_soft}",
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
                f"loss.graph_logit_class_multipliers={slgr_logit}",
            ),
        )
    raise ValueError(f"Unsupported method: {method}")


def run_and_eval(args: argparse.Namespace, dataset: str, backbone: str, method: str, seed: int, label: str, overrides: list[str], command_rows: list[dict[str, object]], status_rows: list[dict[str, object]], test_modes: list[str] | None = None) -> None:
    config = config_path(dataset, backbone)
    modes = test_modes or list(args.test_modes)
    if dataset == "isic2018":
        modes = [mode for mode in modes if mode in {"split", "official_test"}]
    experiment_name = next(value.split("=", 1)[1] for value in overrides if value.startswith("experiment_name="))
    if args.mode in {"train", "train_test"}:
        command = [sys.executable, "scripts/train.py", "--config", str(config), "--set", *overrides]
        run_command_record(
            args,
            command,
            command_rows,
            status_rows,
            dataset,
            backbone,
            method,
            seed,
            label,
            "train",
            skip_if_exists=PROJECT_ROOT / "outputs" / "runs" / experiment_name / "best.pt",
        )
    if args.mode in {"test", "train_test"}:
        for mode in modes:
            command = [sys.executable, "scripts/evaluate.py", "--config", str(config), "--mode", mode, "--set", *overrides]
            run_command_record(
                args,
                command,
                command_rows,
                status_rows,
                dataset,
                backbone,
                method,
                seed,
                label,
                f"test:{mode}",
                skip_if_exists=PROJECT_ROOT / "outputs" / "tests" / f"{experiment_name}_{mode}" / "metrics.json",
            )


def should_run_final_bpf(args: argparse.Namespace, methods: list[str]) -> bool:
    if args.skip_final_bpf:
        return False
    requested_graph_methods = set(methods).intersection(GRAPH_METHODS)
    if not requested_graph_methods:
        return False
    if requested_graph_methods != GRAPH_METHODS:
        missing = ", ".join(sorted(GRAPH_METHODS - requested_graph_methods))
        raise ValueError(f"Final BPF requires graph_soft, graph_logit, and slgr together. Missing: {missing}")
    return True


def test_modes_for_method(args: argparse.Namespace, method: str, methods: list[str]) -> list[str]:
    if should_run_final_bpf(args, methods):
        return ["split", "official_test"] if method in GRAPH_METHODS else ["official_test"]
    return list(args.test_modes)


def run_final_bpf(
    args: argparse.Namespace,
    dataset: str,
    backbone: str,
    item_dir: Path,
    methods: list[str],
    command_rows: list[dict[str, object]],
    status_rows: list[dict[str, object]],
) -> None:
    if not should_run_final_bpf(args, methods):
        return
    if args.mode == "train":
        return

    params_json = item_dir / "bpf_params_split.json"
    final_bpf_root = item_dir / "final_bpf"
    fit_command = [
        sys.executable,
        "scripts/fit_bpf_adjustment.py",
        "--dataset",
        dataset,
        "--backbone",
        backbone,
        "--experiment-tag-base",
        args.experiment_tag_base,
        "--seeds",
        *[str(seed) for seed in args.seeds],
        "--iterations",
        str(args.bpf_iterations),
        "--output-json",
        str(params_json),
    ]
    run_command_record(
        args,
        fit_command,
        command_rows,
        status_rows,
        dataset,
        backbone,
        "final_bpf",
        "all",
        "Fit validation-split BPF",
        "fit_bpf:split",
        skip_if_exists=params_json,
    )

    apply_command = [
        sys.executable,
        "scripts/apply_bpf_adjustment.py",
        "--params-json",
        str(params_json),
        "--mode",
        "official_test",
        "--official-ground-truth-csv",
        official_ground_truth_csv(dataset),
        "--output-root",
        str(final_bpf_root),
    ]
    run_command_record(
        args,
        apply_command,
        command_rows,
        status_rows,
        dataset,
        backbone,
        "final_bpf",
        "all",
        "Apply fixed BPF to official_test",
        "apply_bpf:official_test",
        skip_if_exists=final_bpf_root / "summary_official_test.csv",
    )


def run_command_record(
    args: argparse.Namespace,
    command: list[str],
    command_rows: list[dict[str, object]],
    status_rows: list[dict[str, object]],
    dataset: str,
    backbone: str,
    method: str,
    seed: int | str,
    label: str,
    stage: str,
    skip_if_exists: Path | None = None,
) -> None:
    command_rows.append({"dataset": dataset, "backbone": backbone, "method": method, "seed": seed, "label": label, "stage": stage, "command": shlex.join(command)})
    if args.dry_run:
        return
    if skip_if_exists is not None and skip_if_exists.exists():
        status_rows.append({"dataset": dataset, "backbone": backbone, "method": method, "seed": seed, "stage": stage, "status": "skipped_existing"})
        return
    print("\n" + shlex.join(command))
    try:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        status_rows.append({"dataset": dataset, "backbone": backbone, "method": method, "seed": seed, "stage": stage, "status": "ok"})
    except subprocess.CalledProcessError as exc:
        status_rows.append({"dataset": dataset, "backbone": backbone, "method": method, "seed": seed, "stage": stage, "status": "failed", "returncode": exc.returncode})
        if not args.continue_on_error:
            raise


def resource_overrides(args: argparse.Namespace) -> list[str]:
    overrides = []
    if args.batch_size is not None:
        overrides.append(f"dataset.batch_size={args.batch_size}")
    if args.val_batch_size is not None:
        overrides.append(f"dataset.val_batch_size={args.val_batch_size}")
    if args.num_workers is not None:
        overrides.append(f"dataset.num_workers={args.num_workers}")
    if args.epochs is not None:
        overrides.append(f"train.epochs={args.epochs}")
    if args.lr is not None:
        overrides.append(f"optimizer.lr={args.lr}")
    if args.deterministic:
        overrides.append("train.deterministic=true")
    if args.disable_amp:
        overrides.append("train.amp=false")
    return overrides


def config_path(dataset: str, backbone: str) -> Path:
    return Path("configs") / "experiment" / f"{dataset}_{backbone}_ce.yaml"


def experiment_id(args: argparse.Namespace, dataset: str, backbone: str, method_tag: str, seed: int) -> str:
    return f"{dataset}_{backbone}_{method_tag}_{args.experiment_tag_base}_seed{seed}"


def class_names(dataset: str) -> tuple[str, ...]:
    return ISIC2018_CLASS_NAMES if dataset == "isic2018" else ISIC2019_CLASS_NAMES


def average_confusion_from_files(dataset: str, paths: list[Path]) -> pd.DataFrame:
    names = class_names(dataset)
    frames = [pd.read_csv(path, index_col=0).loc[list(names), list(names)].astype(float) for path in paths]
    return sum(frames) / len(frames)


def write_branch_graphs(dataset: str, average_confusion: Path, soft_path: Path, logit_path: Path) -> None:
    names = class_names(dataset)
    confusion = pd.read_csv(average_confusion, index_col=0).loc[list(names), list(names)].to_numpy(dtype=float)
    adjacency = confusion_to_adjacency(confusion, direction_mix=0.0)
    soft = prepare_label_graph(adjacency, {"graph_topk": 2, "graph_identity_weight": 0.94, "graph_power": 2.1})
    logit = prepare_label_graph(adjacency, {"graph_topk": 2, "graph_identity_weight": 0.92, "graph_power": 2.2})
    pd.DataFrame(soft, index=names, columns=names).to_csv(soft_path)
    pd.DataFrame(logit, index=names, columns=names).to_csv(logit_path)


def class_multiplier(dataset: str, spec: str) -> str:
    allowed = set(class_names(dataset))
    pairs = []
    for item in spec.split(","):
        key, value = item.split(":", 1)
        if key in allowed:
            pairs.append(f"{key}:{value}")
    return ",".join(pairs)


def official_ground_truth_csv(dataset: str) -> str:
    if dataset == "isic2018":
        return "data/raw/2018/ISIC2018_Task3_Test_GroundTruth/ISIC2018_Task3_Test_GroundTruth.csv"
    if dataset == "isic2019":
        return "data/raw/2019/ISIC_2019_Test_GroundTruth.csv"
    raise ValueError(f"Unsupported dataset: {dataset}")


def method_tag(method: str) -> str:
    return {
        "ce": "ce",
        "label_smoothing_ce": "label_smoothing_ce",
        "focal_ce": "focal_ce",
        "class_balanced_ce": "class_balanced_ce",
        "graph_soft": "graph_soft",
        "graph_logit": "graph_logit",
        "slgr": "slgr",
    }[method]


def write_final_item(args: argparse.Namespace, dataset: str, backbone: str, item_dir: Path, methods: list[str]) -> None:
    rows = []
    for method in methods:
        label = build_variant(args, dataset, method, None).label
        for seed in args.seeds:
            exp = experiment_id(args, dataset, backbone, method_tag(method), seed)
            metrics_path = PROJECT_ROOT / "outputs" / "tests" / f"{exp}_official_test" / "metrics.json"
            if not metrics_path.exists():
                continue
            metrics = json.loads(metrics_path.read_text())
            rows.append(
                {
                    "dataset": dataset,
                    "backbone": backbone,
                    "method": method,
                    "display_label": label,
                    "seed": seed,
                    "eval": "official_test",
                    "result_source": "raw_no_bpf" if method in GRAPH_METHODS else "raw_baseline",
                    "balanced_accuracy": metrics.get("balanced_accuracy"),
                    "macro_f1": metrics.get("macro_f1"),
                    "status": "ok",
                }
            )

    bpf_summary_path = item_dir / "final_bpf" / "summary_official_test.csv"
    if bpf_summary_path.exists():
        bpf_summary = pd.read_csv(bpf_summary_path)
        for _, row in bpf_summary.iterrows():
            final_method = BPF_METHOD_TO_FINAL_METHOD.get(str(row["method"]))
            if final_method is None:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "backbone": backbone,
                    "method": final_method,
                    "display_label": BPF_FINAL_LABELS[final_method],
                    "seed": int(row["seed"]),
                    "eval": "official_test",
                    "result_source": "validation_fitted_bpf",
                    "balanced_accuracy": row.get("balanced_accuracy"),
                    "macro_f1": row.get("macro_f1"),
                    "status": "ok",
                }
            )

    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(item_dir / "final_official_metrics_per_run.csv", index=False)
    summary = frame.groupby(["dataset", "backbone", "display_label", "eval"], dropna=False)["balanced_accuracy"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    summary.sort_values(["dataset", "backbone", "eval", "mean"], ascending=[True, True, True, False]).to_csv(item_dir / "final_official_balanced_accuracy_summary.csv", index=False)


def aggregate_final_all(output_root: Path) -> None:
    frames = [pd.read_csv(path) for path in output_root.glob("*/*/final_official_metrics_per_run.csv")]
    if not frames:
        return
    all_runs = pd.concat(frames, ignore_index=True)
    all_runs.to_csv(output_root / "final_official_metrics_per_run_all.csv", index=False)
    summary = all_runs.groupby(["dataset", "backbone", "display_label", "eval"], dropna=False)["balanced_accuracy"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    summary.sort_values(["dataset", "backbone", "eval", "mean"], ascending=[True, True, True, False]).to_csv(output_root / "final_official_balanced_accuracy_summary_all.csv", index=False)


def write_commands(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("#!/usr/bin/env bash\nset -euo pipefail\n\n")
        for row in rows:
            handle.write(f"# {row['dataset']} / {row['backbone']} / {row['method']} / seed{row['seed']} / {row['stage']}\n")
            handle.write(str(row["command"]) + "\n\n")
    path.chmod(0o755)


def write_status(output_root: Path, rows: list[dict[str, object]]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(output_root / "status.csv", index=False)


if __name__ == "__main__":
    main()
