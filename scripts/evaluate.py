#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import ClassificationDataset, build_eval_bundle, build_transforms
from src.models import build_model, resolve_slgr_logit_bias
from src.utils.config import apply_overrides, dump_config, load_config, resolve_project_paths
from src.utils.constants import get_dataset_spec
from src.utils.experiment import resolve_experiment_name, resolve_test_dir
from src.utils.io import ensure_dir, save_json
from src.utils.logger import setup_logger
from src.utils.metrics import build_prediction_frame, build_submission_frame, compute_dataset_metrics, compute_official_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a split or official test set.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--mode", choices=["split", "official_test"], default="split")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--set", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args.set)
    config = resolve_project_paths(config, PROJECT_ROOT)
    resolved_experiment_name = resolve_experiment_name(config)
    config["resolved_experiment_name"] = resolved_experiment_name
    dataset_spec = get_dataset_spec(config["dataset"]["name"])

    default_output_dir = resolve_test_dir(config, args.mode)
    output_dir = ensure_dir(args.output_dir or default_output_dir)
    logger = setup_logger(f"eval.{resolved_experiment_name}.{args.mode}", output_dir / "evaluate.log")
    dump_config(config, output_dir / "config_resolved.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(config["output_root"]) / resolved_experiment_name / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = build_model(
        name=config["model"]["name"],
        num_classes=len(dataset_spec.class_names),
        pretrained=bool(config["model"].get("pretrained", True)),
        slgr_dual_head=bool(config["model"].get("slgr_dual_head", False)),
        slgr_fusion_weight=float(config["model"].get("slgr_fusion_weight", 0.5)),
        slgr_head_jitter_std=float(config["model"].get("slgr_head_jitter_std", 0.0)),
        slgr_logit_bias=resolve_slgr_logit_bias(config["model"].get("slgr_logit_bias"), list(dataset_spec.class_names)),
        slgr_logit_bias_eval_only=bool(config["model"].get("slgr_logit_bias_eval_only", False)),
        slgr_logit_bias_gate=str(config["model"].get("slgr_logit_bias_gate", "none")),
        slgr_logit_bias_gate_threshold=float(config["model"].get("slgr_logit_bias_gate_threshold", 0.0)),
        slgr_logit_bias_gate_gamma=float(config["model"].get("slgr_logit_bias_gate_gamma", 20.0)),
        slgr_logit_bias_gate_space=str(config["model"].get("slgr_logit_bias_gate_space", "prob")),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    transform = build_transforms(
        image_size=int(config["dataset"]["image_size"]),
        is_train=False,
        augment_cfg=config["dataset"].get("augment", {}),
    )

    if args.mode == "split":
        val_frame, image_dir, image_column, id_column = build_eval_bundle(
            config=config,
            spec=dataset_spec,
            mode="split",
        )
        logger.info(
            "Evaluating %s samples for split%s",
            len(val_frame),
            _format_subset_note(val_frame),
        )
        dataset = ClassificationDataset(
            val_frame,
            image_dir=image_dir,
            image_column=image_column,
            id_column=id_column,
            spec=dataset_spec,
            transform=transform,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(config["dataset"].get("val_batch_size", config["dataset"]["batch_size"])),
            shuffle=False,
            num_workers=int(config["dataset"]["num_workers"]),
            pin_memory=True,
        )
        predictions_df, targets, probabilities = run_inference(model, loader, device, dataset_spec, include_targets=True)
        metrics = compute_dataset_metrics(
            dataset_name=dataset_spec.name,
            targets=targets,
            probabilities=probabilities,
            class_names=dataset_spec.class_names,
        )
        save_json(metrics, output_dir / "metrics.json")
        predictions_df.to_csv(output_dir / "predictions.csv", index=False)
        logger.info("Saved split evaluation to %s", output_dir)
        return

    eval_frame, image_dir, image_column, id_column = build_eval_bundle(
        config=config,
        spec=dataset_spec,
        mode="official_test",
    )
    official_subset_applied = bool(eval_frame.attrs.get("subset_applied", False))
    logger.info(
        "Evaluating %s samples for official_test%s",
        len(eval_frame),
        _format_subset_note(eval_frame),
    )
    dataset = ClassificationDataset(
        eval_frame,
        image_dir=image_dir,
        image_column=image_column,
        id_column=id_column,
        spec=dataset_spec,
        transform=transform,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["dataset"].get("val_batch_size", config["dataset"]["batch_size"])),
        shuffle=False,
        num_workers=int(config["dataset"]["num_workers"]),
        pin_memory=True,
    )

    predictions_df, targets, probabilities = run_inference(
        model,
        loader,
        device,
        dataset_spec,
        include_targets=official_subset_applied and dataset.has_targets,
    )

    if official_subset_applied:
        if targets is None:
            raise RuntimeError("Official subset evaluation requires targets in the subset frame.")
        subset_metrics = compute_dataset_metrics(
            dataset_name=dataset_spec.name,
            targets=targets,
            probabilities=probabilities,
            class_names=dataset_spec.class_names,
        )
        subset_metrics["subset_evaluation"] = True
        subset_metrics["subset_eval_mode"] = "official_test"
        subset_metrics["subset_original_count"] = int(eval_frame.attrs.get("subset_original_count", len(eval_frame)))
        official_submission = build_submission_frame(dataset_name=dataset_spec.name, predictions_df=predictions_df)
        save_json(subset_metrics, output_dir / "metrics.json")
        predictions_df.to_csv(output_dir / "predictions.csv", index=False)
        official_submission.to_csv(output_dir / "official_submission.csv", index=False)
        logger.info("Saved official-test subset evaluation to %s", output_dir)
        return

    ground_truth_csv = (
        Path(config["dataset"]["dataset_root"]) / "ISIC_2019_Test_GroundTruth.csv"
        if dataset_spec.name == "isic2019"
        else Path(config["dataset"]["official_ground_truth_csv"])
    )

    official_metrics = compute_official_metrics(
        dataset_name=dataset_spec.name,
        ground_truth_csv=ground_truth_csv,
        predictions_df=predictions_df,
    )

    official_submission = build_submission_frame(dataset_name=dataset_spec.name, predictions_df=predictions_df)

    save_json(official_metrics, output_dir / "metrics.json")
    predictions_df.to_csv(output_dir / "predictions.csv", index=False)
    official_submission.to_csv(output_dir / "official_submission.csv", index=False)
    logger.info("Saved official-test evaluation to %s", output_dir)


def _format_subset_note(frame: pd.DataFrame) -> str:
    if not bool(frame.attrs.get("subset_applied", False)):
        return ""
    original_count = int(frame.attrs.get("subset_original_count", len(frame)))
    subset_name = str(frame.attrs.get("subset_name", "subset"))
    return f" ({subset_name} subset from {original_count})"


def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    dataset_spec,
    include_targets: bool,
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray]:
    sample_ids: list[str] = []
    targets_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="infer", leave=False):
            images = batch["image"].to(device, non_blocking=True)
            outputs = model(images)
            logits = _primary_logits(outputs)
            probabilities = (
                torch.softmax(logits, dim=1)
                if dataset_spec.task_type == "single_label"
                else torch.sigmoid(logits)
            ).cpu().numpy()

            sample_ids.extend(batch["sample_id"])
            probs_list.append(probabilities)
            if include_targets:
                targets_list.append(batch["target"].cpu().numpy())

    probs_np = np.concatenate(probs_list, axis=0)

    if include_targets:
        targets_np = np.concatenate(targets_list, axis=0)
        predictions_df = build_prediction_frame(sample_ids, targets_np, probs_np, dataset_spec)
        return predictions_df, targets_np, probs_np

    predictions_df = build_prediction_frame(sample_ids, None, probs_np, dataset_spec)
    return predictions_df, None, probs_np


def _primary_logits(outputs: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    if isinstance(outputs, dict):
        if "logits" not in outputs:
            raise KeyError("Model output dict must contain a 'logits' tensor.")
        return outputs["logits"]
    return outputs


if __name__ == "__main__":
    main()
