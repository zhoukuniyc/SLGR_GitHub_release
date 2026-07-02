#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.constants import get_dataset_spec
from src.utils.io import save_json
from src.utils.metrics import build_prediction_frame, compute_dataset_metrics, compute_official_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply fixed validation-fitted BPF parameters to split or official_test.")
    parser.add_argument("--params-json", required=True)
    parser.add_argument("--mode", choices=["split", "official_test"], required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--official-ground-truth-csv", default=None, help="Only used to compute metrics after applying fixed parameters.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = json.loads(Path(args.params_json).read_text())
    if params.get("official_test_used_for_fitting"):
        raise ValueError("Refusing to apply parameters marked as fitted with official_test labels.")
    if params.get("fitted_on") != "split":
        raise ValueError("BPF parameters must be fitted_on='split'.")

    dataset = params["dataset"]
    backbone = params["backbone"]
    tag_base = params["experiment_tag_base"]
    seeds = [int(seed) for seed in params["seeds"]]
    class_names = list(params["class_names"])
    spec = get_dataset_spec(dataset)
    output_root = Path(args.output_root)

    all_rows = []
    for method_key, method_name in [
        ("graph_soft_affine", "graph_soft"),
        ("graph_logit_affine", "graph_logit"),
        ("slgr_bpf", "slgr"),
    ]:
        method_dir = output_root / method_key / args.mode
        rows = []
        for seed in seeds:
            output_dir = method_dir / f"seed{seed}"
            output_dir.mkdir(parents=True, exist_ok=True)
            if method_key == "slgr_bpf":
                predictions, probabilities, targets = apply_slgr(params, seed, args.mode, spec, class_names)
            else:
                predictions, probabilities, targets = apply_affine(params[method_key.replace("_affine", "") + "_affine"], dataset, backbone, tag_base, method_name, seed, args.mode, spec, class_names)
            predictions.to_csv(output_dir / "predictions.csv", index=False)
            metrics = build_metrics(args, dataset, targets, probabilities, predictions, class_names)
            metrics.update({"dataset": dataset, "backbone": backbone, "method": method_key, "seed": seed, "mode": args.mode, "params_json": str(Path(args.params_json))})
            save_json(metrics, output_dir / "metrics.json")
            rows.append({"seed": seed, "balanced_accuracy": metrics.get("balanced_accuracy"), "macro_f1": metrics.get("macro_f1")})
        summary = pd.DataFrame(rows)
        summary.to_csv(method_dir / "summary.csv", index=False)
        for row in rows:
            all_rows.append({"dataset": dataset, "backbone": backbone, "method": method_key, "mode": args.mode, **row})
    pd.DataFrame(all_rows).to_csv(output_root / f"summary_{args.mode}.csv", index=False)
    print(f"Applied fixed BPF parameters to {args.mode}: {output_root}")


def prediction_path(dataset: str, backbone: str, tag_base: str, method: str, seed: int, mode: str) -> Path:
    exp = f"{dataset}_{backbone}_{method}_{tag_base}_seed{seed}"
    return PROJECT_ROOT / "outputs" / "tests" / f"{exp}_{mode}" / "predictions.csv"


def apply_affine(param_block: dict, dataset: str, backbone: str, tag_base: str, method: str, seed: int, mode: str, spec, class_names: list[str]):
    frame = read_prediction(prediction_path(dataset, backbone, tag_base, method, seed, mode), class_names)
    prob = frame[prob_columns(class_names)].to_numpy(dtype=float)
    logits = np.log(np.clip(prob, 1e-12, 1.0)) * values(param_block["class_scales"], class_names).reshape(1, -1) + values(param_block["class_bias"], class_names).reshape(1, -1)
    adjusted = softmax(logits)
    targets = frame["true_idx"].to_numpy(dtype=int) if "true_idx" in frame else None
    predictions = build_prediction_frame(frame[spec.submission_id_column].astype(str).tolist(), targets, adjusted, spec)
    return predictions, adjusted, targets


def apply_slgr(params: dict, seed: int, mode: str, spec, class_names: list[str]):
    dataset, backbone, tag_base = params["dataset"], params["backbone"], params["experiment_tag_base"]
    slgr = read_prediction(prediction_path(dataset, backbone, tag_base, "slgr", seed, mode), class_names)
    graph_soft = read_prediction(prediction_path(dataset, backbone, tag_base, "graph_soft", seed, mode), class_names)
    graph_logit = read_prediction(prediction_path(dataset, backbone, tag_base, "graph_logit", seed, mode), class_names)
    id_col = spec.submission_id_column
    order = slgr[[id_col]].copy()
    sources = {}
    for name, frame in [("graph_soft", graph_soft), ("graph_logit", graph_logit)]:
        aligned = order.merge(frame[[id_col, *prob_columns(class_names)]], on=id_col, how="left")
        if aligned[prob_columns(class_names)].isna().any().any():
            raise RuntimeError(f"Prediction alignment failed for {name} seed {seed} mode {mode}")
        sources[name] = aligned[prob_columns(class_names)].to_numpy(dtype=float)
    prob = slgr[prob_columns(class_names)].to_numpy(dtype=float)
    block = params["slgr_bpf"]
    logits = np.log(np.clip(prob, 1e-12, 1.0)) * values(block["class_scales"], class_names).reshape(1, -1) + values(block["class_bias"], class_names).reshape(1, -1)
    adjusted = softmax(logits)
    apply_rules_in_place(adjusted, sources, block.get("fallback_rules", []), class_names)
    targets = slgr["true_idx"].to_numpy(dtype=int) if "true_idx" in slgr else None
    predictions = build_prediction_frame(slgr[id_col].astype(str).tolist(), targets, adjusted, spec)
    return predictions, adjusted, targets


def read_prediction(path: Path, class_names: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    if "image" in frame:
        frame["image"] = frame["image"].astype(str).str.replace(r"\.jpg$", "", case=False, regex=True)
    missing = [col for col in prob_columns(class_names) if col not in frame]
    if missing:
        raise KeyError(f"Missing probability columns in {path}: {missing}")
    return frame


def apply_rules_in_place(probabilities: np.ndarray, sources: dict[str, np.ndarray], rules: list[dict], class_names: list[str]) -> None:
    original_top = probabilities.argmax(axis=1).copy()
    slgr_margin, slgr_conf = margin_conf(probabilities)
    for rule in rules:
        source = rule["source"]
        source_prob = sources[source]
        source_margin, source_conf = margin_conf(source_prob)
        source_pred = source_prob.argmax(axis=1)
        class_index = class_names.index(rule["class"])
        top_mask = original_top == class_index
        feature = rule["feature"]
        if rule["op"] == "all":
            mask = top_mask
        else:
            feature_values = {
                "slgr_margin": slgr_margin,
                "slgr_conf": slgr_conf,
                "src_margin": source_margin,
                "src_conf": source_conf,
                "src_minus_slgr_conf": source_conf - slgr_conf,
                "src_agrees_slgr": (source_pred == original_top).astype(float),
            }[feature]
            threshold = float(rule["threshold"])
            if rule["op"] == "le":
                mask = top_mask & (feature_values <= threshold)
            elif rule["op"] == "ge":
                mask = top_mask & (feature_values >= threshold)
            else:
                raise ValueError(f"Unsupported rule op: {rule['op']}")
        probabilities[mask] = source_prob[mask]


def build_metrics(args: argparse.Namespace, dataset: str, targets: np.ndarray | None, probabilities: np.ndarray, predictions: pd.DataFrame, class_names: list[str]) -> dict:
    if targets is not None:
        return compute_dataset_metrics(dataset, targets, probabilities, class_names)
    if args.mode == "official_test":
        if not args.official_ground_truth_csv:
            raise ValueError("--official-ground-truth-csv is required to compute official_test metrics.")
        return compute_official_metrics(dataset, args.official_ground_truth_csv, predictions)
    return {"balanced_accuracy": None, "macro_f1": None}


def prob_columns(class_names: list[str]) -> list[str]:
    return [f"prob_{name}" for name in class_names]


def values(mapping: dict[str, float], class_names: list[str]) -> np.ndarray:
    return np.array([float(mapping[name]) for name in class_names], dtype=float)


def softmax(logits: np.ndarray) -> np.ndarray:
    centered = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(centered)
    return exp / exp.sum(axis=1, keepdims=True)


def margin_conf(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    top2 = np.partition(prob, -2, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0], top2[:, 1]


if __name__ == "__main__":
    main()
