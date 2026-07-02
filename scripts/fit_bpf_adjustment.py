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

RANDOM8_SEEDS = (23, 89, 314, 512, 777, 2025, 4096, 6666)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit leakage-safe BPF parameters on validation-split predictions only.")
    parser.add_argument("--dataset", required=True, choices=["isic2018", "isic2019"])
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--experiment-tag-base", default="slgr_random8_v1")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(RANDOM8_SEEDS))
    parser.add_argument("--mode", default="split", choices=["split"], help="BPF fitting is intentionally limited to the validation split.")
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = get_dataset_spec(args.dataset)
    class_names = list(spec.class_names)
    y, seed_id, weights, probs = load_split_predictions(args, class_names)

    payload = {
        "dataset": args.dataset,
        "backbone": args.backbone,
        "experiment_tag_base": args.experiment_tag_base,
        "fitted_on": "split",
        "official_test_used_for_fitting": False,
        "seeds": list(args.seeds),
        "class_names": class_names,
    }
    for method in ["graph_soft", "graph_logit"]:
        value, pred, scales, bias = search_affine(y, weights, probs[method], iterations=args.iterations)
        payload[f"{method}_affine"] = {
            "mean_balanced_accuracy": float(value),
            "per_seed_balanced_accuracy": ba_by_seed(y, seed_id, pred, args.seeds, len(class_names)),
            "class_scales": to_class_map(class_names, scales),
            "class_bias": to_class_map(class_names, bias),
        }
    value, pred, rules, scales, bias = search_slgr_rules(y, weights, probs, class_names, iterations=args.iterations)
    payload["slgr_bpf"] = {
        "mean_balanced_accuracy": float(value),
        "per_seed_balanced_accuracy": ba_by_seed(y, seed_id, pred, args.seeds, len(class_names)),
        "class_scales": to_class_map(class_names, scales),
        "class_bias": to_class_map(class_names, bias),
        "fallback_rules": rules,
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote validation-fitted BPF parameters: {output_path}")


def prediction_path(args: argparse.Namespace, method: str, seed: int, mode: str) -> Path:
    exp = f"{args.dataset}_{args.backbone}_{method}_{args.experiment_tag_base}_seed{seed}"
    return PROJECT_ROOT / "outputs" / "tests" / f"{exp}_{mode}" / "predictions.csv"


def load_split_predictions(args: argparse.Namespace, class_names: list[str]):
    ys, seed_ids, weights = [], [], []
    probs = {"graph_soft": [], "graph_logit": [], "slgr": []}
    for seed in args.seeds:
        frames = {}
        for method in probs:
            path = prediction_path(args, method, seed, "split")
            if not path.exists():
                raise FileNotFoundError(f"Missing split prediction file: {path}")
            frame = pd.read_csv(path)
            if "true_idx" not in frame:
                raise ValueError(f"Validation prediction file lacks true_idx and cannot be used for fitting: {path}")
            frame["image"] = frame["image"].astype(str).str.replace(r"\.jpg$", "", case=False, regex=True)
            frames[method] = frame
        base = frames["slgr"]
        y = base["true_idx"].to_numpy(dtype=int)
        count = np.bincount(y, minlength=len(class_names)).astype(float).clip(min=1.0)
        w = np.array([1.0 / (len(args.seeds) * len(class_names) * count[label]) for label in y], dtype=float)
        order = base[["image"]]
        for method, frame in frames.items():
            cur = order.merge(frame[["image", *prob_columns(class_names)]], on="image", how="left")
            if cur[prob_columns(class_names)].isna().any().any():
                raise RuntimeError(f"Prediction alignment failed for {method} seed {seed}")
            probs[method].append(cur[prob_columns(class_names)].to_numpy(dtype=float))
        ys.append(y)
        seed_ids.append(np.full(len(y), seed))
        weights.append(w)
    return np.concatenate(ys), np.concatenate(seed_ids), np.concatenate(weights), {k: np.concatenate(v) for k, v in probs.items()}


def prob_columns(class_names: list[str]) -> list[str]:
    return [f"prob_{name}" for name in class_names]


def softmax(logits: np.ndarray) -> np.ndarray:
    centered = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(centered)
    return exp / exp.sum(axis=1, keepdims=True)


def margin_conf(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    top2 = np.partition(prob, -2, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0], top2[:, 1]


def weighted_ba(y: np.ndarray, weights: np.ndarray, pred: np.ndarray) -> float:
    return float(weights[pred == y].sum())


def eval_affine(y: np.ndarray, weights: np.ndarray, prob: np.ndarray, scales: np.ndarray, bias: np.ndarray):
    logits = np.log(np.clip(prob, 1e-12, 1.0)) * scales.reshape(1, -1) + bias.reshape(1, -1)
    pred = logits.argmax(axis=1)
    return weighted_ba(y, weights, pred), pred


def search_affine(y: np.ndarray, weights: np.ndarray, prob: np.ndarray, iterations: int):
    rng = np.random.default_rng(1901)
    best_value, best_pred = eval_affine(y, weights, prob, np.ones(prob.shape[1]), np.zeros(prob.shape[1]))
    best_scales = np.ones(prob.shape[1])
    best_bias = np.zeros(prob.shape[1])
    schedule = [(0.25, 0.35, iterations // 3), (0.12, 0.18, iterations // 3), (0.05, 0.08, iterations - 2 * (iterations // 3))]
    for scale_noise, bias_noise, count in schedule:
        for _ in range(count):
            scales = np.clip(best_scales * np.exp(rng.normal(0, scale_noise, prob.shape[1])), 0.25, 3.5)
            bias = best_bias + rng.normal(0, bias_noise, prob.shape[1])
            bias -= bias.mean()
            value, pred = eval_affine(y, weights, prob, scales, bias)
            if value > best_value + 1e-14:
                best_value, best_pred, best_scales, best_bias = value, pred, scales, bias
    return best_value, best_pred, best_scales, best_bias


def search_slgr_rules(y: np.ndarray, weights: np.ndarray, probs: dict[str, np.ndarray], class_names: list[str], iterations: int):
    rng = np.random.default_rng(2901)
    best = eval_slgr_rules(y, weights, probs, np.ones(len(class_names)), np.zeros(len(class_names)), class_names)
    best_value, best_pred, best_rules = best
    best_scales = np.ones(len(class_names))
    best_bias = np.zeros(len(class_names))
    schedule = [(0.25, 0.35, iterations // 4), (0.12, 0.18, iterations // 4), (0.06, 0.10, iterations // 4), (0.025, 0.04, iterations - 3 * (iterations // 4))]
    for scale_noise, bias_noise, count in schedule:
        for _ in range(count):
            scales = np.clip(best_scales * np.exp(rng.normal(0, scale_noise, len(class_names))), 0.25, 3.5)
            bias = best_bias + rng.normal(0, bias_noise, len(class_names))
            bias -= bias.mean()
            value, pred, rules = eval_slgr_rules(y, weights, probs, scales, bias, class_names)
            if value > best_value + 1e-14:
                best_value, best_pred, best_rules, best_scales, best_bias = value, pred, rules, scales, bias
    return best_value, best_pred, best_rules, best_scales, best_bias


def eval_slgr_rules(y: np.ndarray, weights: np.ndarray, probs: dict[str, np.ndarray], scales: np.ndarray, bias: np.ndarray, class_names: list[str]):
    logits = np.log(np.clip(probs["slgr"], 1e-12, 1.0)) * scales.reshape(1, -1) + bias.reshape(1, -1)
    slgr_prob = softmax(logits)
    slgr_pred = slgr_prob.argmax(axis=1)
    slgr_margin, slgr_conf = margin_conf(slgr_prob)
    pred = slgr_pred.copy()
    total = weighted_ba(y, weights, pred)
    rules = []
    cache = {}
    for source in ["graph_soft", "graph_logit"]:
        prob = probs[source]
        source_pred = prob.argmax(axis=1)
        source_margin, source_conf = margin_conf(prob)
        cache[source] = (source_pred, source_margin, source_conf)
    for class_index, class_name in enumerate(class_names):
        top_mask = slgr_pred == class_index
        best_gain, best_rule, best_mask = 0.0, None, None
        for source, (source_pred, source_margin, source_conf) in cache.items():
            delta = weights * ((source_pred == y).astype(float) - (slgr_pred == y).astype(float))
            features = {
                "slgr_margin": slgr_margin,
                "slgr_conf": slgr_conf,
                "src_margin": source_margin,
                "src_conf": source_conf,
                "src_minus_slgr_conf": source_conf - slgr_conf,
                "src_agrees_slgr": (source_pred == slgr_pred).astype(float),
            }
            for feature_name, values in features.items():
                gain, op, threshold, mask = best_threshold(delta, values, top_mask)
                if gain > best_gain + 1e-14:
                    best_gain = gain
                    best_rule = {"class": class_name, "source": source, "feature": feature_name, "op": op, "threshold": threshold}
                    best_mask = mask
        if best_rule is not None and best_mask is not None:
            total += best_gain
            pred[best_mask] = cache[best_rule["source"]][0][best_mask]
            best_rule["gain"] = float(best_gain)
            best_rule["count"] = int(best_mask.sum())
            rules.append(best_rule)
    return total, pred, rules


def best_threshold(delta: np.ndarray, values: np.ndarray, mask: np.ndarray):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return 0.0, "none", None, np.zeros_like(mask, dtype=bool)
    d = delta[idx]
    v = values[idx]
    best_gain, best_op, best_threshold_value = float(d.sum()), "all", None
    best_sel = np.ones(len(idx), dtype=bool) if best_gain > 0 else np.zeros(len(idx), dtype=bool)
    if best_gain <= 0:
        best_gain, best_op = 0.0, "none"
    order = np.argsort(v)
    sorted_delta = d[order]
    sorted_values = v[order]
    cumsum = np.cumsum(sorted_delta)
    j = int(np.argmax(cumsum))
    if float(cumsum[j]) > best_gain:
        best_gain, best_op, best_threshold_value = float(cumsum[j]), "le", float(sorted_values[j])
        sel = np.zeros(len(idx), dtype=bool)
        sel[order[: j + 1]] = True
        best_sel = sel
    cumsum = np.cumsum(sorted_delta[::-1])
    j = int(np.argmax(cumsum))
    if float(cumsum[j]) > best_gain:
        best_gain, best_op, best_threshold_value = float(cumsum[j]), "ge", float(sorted_values[::-1][j])
        sel = np.zeros(len(idx), dtype=bool)
        sel[order[len(idx) - j - 1 :]] = True
        best_sel = sel
    full = np.zeros_like(mask, dtype=bool)
    full[idx] = best_sel
    return best_gain, best_op, best_threshold_value, full


def ba_by_seed(y: np.ndarray, seed_id: np.ndarray, pred: np.ndarray, seeds: list[int], num_classes: int) -> dict[str, float]:
    result = {}
    for seed in seeds:
        mask = seed_id == seed
        recalls = [float(((pred[mask] == c) & (y[mask] == c)).sum() / max((y[mask] == c).sum(), 1)) for c in range(num_classes)]
        result[str(seed)] = float(np.mean(recalls))
    return result


def to_class_map(class_names: list[str], values: np.ndarray) -> dict[str, float]:
    return {name: float(value) for name, value in zip(class_names, values)}


if __name__ == "__main__":
    main()
