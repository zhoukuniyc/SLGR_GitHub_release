from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score

from src.utils.constants import DatasetSpec, get_dataset_spec


def compute_dataset_metrics(
    dataset_name: str,
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    spec = get_dataset_spec(dataset_name)
    class_names = list(class_names or spec.class_names)

    if spec.task_type == "single_label":
        metrics = _compute_single_label_metrics(targets, probabilities, class_names)
    else:
        metrics = _compute_multi_label_metrics(targets, probabilities, class_names, threshold=spec.threshold)

    return _attach_metric_metadata(metrics, spec)


def build_prediction_frame(
    sample_ids: list[str],
    targets: np.ndarray | None,
    probabilities: np.ndarray,
    spec: DatasetSpec,
) -> pd.DataFrame:
    id_column = spec.submission_id_column
    frame = pd.DataFrame({id_column: sample_ids})

    if spec.task_type == "single_label":
        pred_idx = probabilities.argmax(axis=1).astype(int)
        frame["pred_idx"] = pred_idx
        frame["pred_label"] = frame["pred_idx"].map({index: name for index, name in enumerate(spec.class_names)})
        if targets is not None:
            true_idx = targets.astype(int)
            frame["true_idx"] = true_idx
            frame["true_label"] = frame["true_idx"].map({index: name for index, name in enumerate(spec.class_names)})
        for class_index, class_name in enumerate(spec.class_names):
            frame[f"prob_{class_name}"] = probabilities[:, class_index]
        return frame

    binary_predictions = (probabilities >= spec.threshold).astype(np.int32)
    for class_index, class_name in enumerate(spec.class_names):
        frame[f"prob_{class_name}"] = probabilities[:, class_index]
        frame[f"pred_{class_name}"] = binary_predictions[:, class_index]
        if targets is not None:
            frame[f"true_{class_name}"] = targets[:, class_index].astype(np.int32)
    return frame


def confusion_to_dataframe(confusion: np.ndarray, class_names: list[str] | tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(confusion, index=class_names, columns=class_names)


def compute_official_metrics(
    dataset_name: str,
    ground_truth_csv: str | Path,
    predictions_df: pd.DataFrame,
) -> dict[str, Any]:
    spec = get_dataset_spec(dataset_name)
    if dataset_name == "isic2019":
        return _compute_isic2019_official_metrics(ground_truth_csv, predictions_df, spec)

    if spec.task_type == "single_label":
        return _compute_generic_single_label_official_metrics(ground_truth_csv, predictions_df, spec)

    return _compute_generic_multi_label_official_metrics(ground_truth_csv, predictions_df, spec)


def build_submission_frame(
    dataset_name: str,
    predictions_df: pd.DataFrame,
) -> pd.DataFrame:
    spec = get_dataset_spec(dataset_name)
    id_column = spec.submission_id_column

    submission = predictions_df[[id_column, *[f"prob_{class_name}" for class_name in spec.class_names]]].copy()
    submission.rename(columns={f"prob_{class_name}": class_name for class_name in spec.class_names}, inplace=True)
    return submission[[id_column, *spec.class_names]]


def compute_isic2019_official_metrics_from_submission(
    ground_truth_csv: str | Path,
    submission_df: pd.DataFrame,
) -> dict[str, Any]:
    spec = get_dataset_spec("isic2019")
    truth = pd.read_csv(Path(ground_truth_csv))
    official_class_names = list(spec.official_class_names or ())
    required_truth_cols = ["image", *official_class_names, "score_weight", "validation_weight"]
    missing_truth_cols = [column for column in required_truth_cols if column not in truth.columns]
    if missing_truth_cols:
        raise KeyError(f"Missing columns in ground truth file: {missing_truth_cols}")

    required_submission_cols = ["image", *official_class_names]
    missing_submission_cols = [column for column in required_submission_cols if column not in submission_df.columns]
    if missing_submission_cols:
        raise KeyError(f"Missing columns in submission frame: {missing_submission_cols}")

    submission = submission_df[required_submission_cols].copy()
    submission["image"] = submission["image"].astype(str).str.replace(r"\.jpg$", "", case=False, regex=True)

    known_truth_sum = truth[official_class_names].sum(axis=1)
    ignored_unknown_count = int((known_truth_sum <= 0.0).sum())
    truth = truth[known_truth_sum > 0.0].copy()

    merged = truth.merge(submission, on="image", how="inner", suffixes=("_true", "_pred"))
    if len(merged) != len(truth):
        raise ValueError("Prediction rows do not align with official test ground truth.")

    true_scores = merged[[f"{class_name}_true" for class_name in official_class_names]].to_numpy(dtype=np.float64)
    pred_scores = merged[[f"{class_name}_pred" for class_name in official_class_names]].to_numpy(dtype=np.float64)
    true_labels = true_scores.argmax(axis=1)
    pred_labels = pred_scores.argmax(axis=1)
    score_weight = merged["score_weight"].to_numpy(dtype=np.float64)
    validation_weight = merged["validation_weight"].to_numpy(dtype=np.float64)

    score_confusion = _weighted_multiclass_confusion(true_labels, pred_labels, score_weight, len(official_class_names))
    validation_confusion = _weighted_multiclass_confusion(
        true_labels,
        pred_labels,
        validation_weight,
        len(official_class_names),
    )
    balanced_accuracy, official_per_class_recall = _balanced_accuracy_from_confusion(score_confusion)
    validation_balanced_accuracy, validation_per_class_recall = _balanced_accuracy_from_confusion(validation_confusion)

    metrics = {
        "balanced_accuracy": float(balanced_accuracy),
        "validation_balanced_accuracy": float(validation_balanced_accuracy),
        "official_per_class_recall": {
            class_name: float(recall_value)
            for class_name, recall_value in zip(official_class_names, official_per_class_recall)
        },
        "official_validation_per_class_recall": {
            class_name: float(recall_value)
            for class_name, recall_value in zip(official_class_names, validation_per_class_recall)
        },
        "official_confusion_matrix": score_confusion.tolist(),
        "official_validation_confusion_matrix": validation_confusion.tolist(),
        "official_score_weight_sum": float(score_weight.sum()),
        "official_validation_weight_sum": float(validation_weight.sum()),
        "official_ignored_unknown_count": ignored_unknown_count,
        "official_evaluated_class_names": official_class_names,
    }
    return _attach_metric_metadata(metrics, spec)


def _compute_single_label_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities.argmax(axis=1)
    confusion = confusion_matrix(targets, predictions, labels=np.arange(len(class_names)))

    accuracy = float(accuracy_score(targets, predictions))
    macro_f1 = float(f1_score(targets, predictions, average="macro", zero_division=0))
    per_class_recall = _per_class_recall(confusion)
    balanced_accuracy = float(np.mean(per_class_recall))
    macro_auc = _macro_auc_ovr(targets, probabilities, len(class_names))

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_recall": balanced_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_auc_ovr": macro_auc,
        "per_class_recall": {
            class_name: float(recall_value) for class_name, recall_value in zip(class_names, per_class_recall)
        },
        "confusion_matrix": confusion.tolist(),
    }


def _compute_multi_label_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    threshold: float,
) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int32)

    per_category: dict[str, dict[str, float]] = {}
    dice_values: list[float] = []
    balanced_accuracy_values: list[float] = []
    auc_values: list[float] = []
    ap_values: list[float] = []

    for class_index, class_name in enumerate(class_names):
        truth = targets[:, class_index].astype(np.int32)
        pred = predictions[:, class_index]
        scores = probabilities[:, class_index]

        tp = float(np.sum((truth == 1) & (pred == 1)))
        tn = float(np.sum((truth == 0) & (pred == 0)))
        fp = float(np.sum((truth == 0) & (pred == 1)))
        fn = float(np.sum((truth == 1) & (pred == 0)))

        sensitivity = _safe_div(tp, tp + fn)
        specificity = _safe_div(tn, tn + fp)
        accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
        dice = _safe_div(2.0 * tp, 2.0 * tp + fp + fn)
        ppv = _safe_div(tp, tp + fp)
        npv = _safe_div(tn, tn + fn)
        balanced_accuracy = 0.5 * (sensitivity + specificity)

        auc = _safe_binary_auc(truth, scores)
        ap = _safe_average_precision(truth, scores)

        per_category[class_name] = {
            "accuracy": accuracy,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "dice": dice,
            "ppv": ppv,
            "npv": npv,
            "balanced_accuracy": balanced_accuracy,
            "auc": auc,
            "ap": ap,
        }

        dice_values.append(dice)
        balanced_accuracy_values.append(balanced_accuracy)
        if not np.isnan(auc):
            auc_values.append(auc)
        if not np.isnan(ap):
            ap_values.append(ap)

    macro_dice = float(np.mean(dice_values)) if dice_values else float("nan")
    macro_balanced_accuracy = float(np.mean(balanced_accuracy_values)) if balanced_accuracy_values else float("nan")
    macro_auc = float(np.mean(auc_values)) if auc_values else float("nan")
    macro_ap = float(np.mean(ap_values)) if ap_values else float("nan")

    return {
        "dice_coefficient": macro_dice,
        "macro_f1": macro_dice,
        "macro_balanced_accuracy": macro_balanced_accuracy,
        "balanced_accuracy": macro_balanced_accuracy,
        "macro_auc_ovr": macro_auc,
        "macro_average_precision": macro_ap,
        "threshold": float(threshold),
        "per_category": per_category,
    }


def _compute_isic2019_official_metrics(
    ground_truth_csv: str | Path,
    predictions_df: pd.DataFrame,
    spec: DatasetSpec,
) -> dict[str, Any]:
    submission = build_submission_frame(spec.name, predictions_df)
    metrics = compute_isic2019_official_metrics_from_submission(ground_truth_csv, submission)
    return _attach_metric_metadata(metrics, spec)


def _compute_generic_single_label_official_metrics(
    ground_truth_csv: str | Path,
    predictions_df: pd.DataFrame,
    spec: DatasetSpec,
) -> dict[str, Any]:
    truth = pd.read_csv(Path(ground_truth_csv))
    truth = _prepare_truth_frame(truth, spec)
    submission = build_submission_frame(spec.name, predictions_df)

    id_column = spec.submission_id_column
    submission[id_column] = submission[id_column].astype(str).str.replace(r"\.jpg$", "", case=False, regex=True)
    truth = truth[[id_column, "label_idx"]].copy()
    truth[id_column] = truth[id_column].astype(str)

    merged = truth.merge(submission, on=id_column, how="inner")
    if len(merged) != len(truth):
        raise ValueError("Prediction rows do not align with ground truth.")

    targets = merged["label_idx"].to_numpy(dtype=np.int64)
    probabilities = merged[list(spec.class_names)].to_numpy(dtype=np.float64)
    metrics = _compute_single_label_metrics(targets, probabilities, list(spec.class_names))
    return _attach_metric_metadata(metrics, spec)


def _compute_generic_multi_label_official_metrics(
    ground_truth_csv: str | Path,
    predictions_df: pd.DataFrame,
    spec: DatasetSpec,
) -> dict[str, Any]:
    truth = pd.read_csv(Path(ground_truth_csv))
    id_column = spec.submission_id_column
    required_truth_cols = [id_column, *spec.class_names]
    missing_truth_cols = [column for column in required_truth_cols if column not in truth.columns]
    if missing_truth_cols:
        raise KeyError(f"Missing columns in ground truth file: {missing_truth_cols}")

    submission = build_submission_frame(spec.name, predictions_df)
    submission[id_column] = submission[id_column].astype(str)
    truth[id_column] = truth[id_column].astype(str)

    merged = truth.merge(submission, on=id_column, how="inner", suffixes=("_true", "_pred"))
    if len(merged) != len(truth):
        raise ValueError("Prediction rows do not align with ground truth.")

    targets = merged[[f"{class_name}_true" for class_name in spec.class_names]].to_numpy(dtype=np.float64)
    probabilities = merged[[f"{class_name}_pred" for class_name in spec.class_names]].to_numpy(dtype=np.float64)
    metrics = _compute_multi_label_metrics(targets, probabilities, list(spec.class_names), threshold=spec.threshold)
    return _attach_metric_metadata(metrics, spec)


def _prepare_truth_frame(truth: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    truth = truth.copy()
    if "label_idx" in truth.columns:
        return truth
    if "label_name" in truth.columns:
        truth["label_idx"] = truth["label_name"].map({name: index for index, name in enumerate(spec.class_names)})
        return truth
    if all(class_name in truth.columns for class_name in spec.class_names):
        label_matrix = truth[list(spec.class_names)].to_numpy(dtype=np.float64)
        row_sums = label_matrix.sum(axis=1)
        if np.allclose(row_sums, 1.0):
            truth["label_idx"] = label_matrix.argmax(axis=1).astype(int)
            return truth
    raise ValueError("Could not derive single-label targets from ground truth file.")


def _attach_metric_metadata(metrics: dict[str, Any], spec: DatasetSpec) -> dict[str, Any]:
    metric_key = spec.primary_metric_key
    metric_value = float(metrics[metric_key])
    metrics["dataset_name"] = spec.name
    metrics["primary_metric"] = metric_value
    metrics["primary_metric_key"] = metric_key
    metrics["primary_metric_label"] = spec.primary_metric_label
    metrics["leaderboard_metric"] = metric_value
    metrics["leaderboard_metric_key"] = metric_key
    metrics["leaderboard_metric_label"] = spec.primary_metric_label
    return metrics


def _per_class_recall(confusion: np.ndarray) -> np.ndarray:
    true_counts = confusion.sum(axis=1).clip(min=1)
    return np.diag(confusion) / true_counts


def _macro_auc_ovr(targets: np.ndarray, probabilities: np.ndarray, num_classes: int) -> float:
    one_hot = np.zeros((len(targets), num_classes), dtype=np.float64)
    one_hot[np.arange(len(targets)), targets.astype(int)] = 1.0
    auc_values: list[float] = []
    for class_index in range(num_classes):
        truth = one_hot[:, class_index]
        scores = probabilities[:, class_index]
        if truth.min() == truth.max():
            continue
        try:
            auc_values.append(float(roc_auc_score(truth, scores)))
        except ValueError:
            continue
    if not auc_values:
        return float("nan")
    return float(np.mean(auc_values))


def _weighted_multiclass_confusion(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    weights: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    confusion = np.zeros((num_classes, num_classes), dtype=np.float64)
    for true_label, pred_label, weight in zip(true_labels.astype(int), pred_labels.astype(int), weights.astype(float)):
        if weight <= 0.0:
            continue
        confusion[true_label, pred_label] += weight
    return confusion


def _balanced_accuracy_from_confusion(
    confusion: np.ndarray,
) -> float:
    positive_incidence = confusion.sum(axis=1)
    per_class_recall = np.divide(
        np.diag(confusion),
        positive_incidence,
        out=np.zeros_like(positive_incidence, dtype=np.float64),
        where=positive_incidence > 0.0,
    )
    return float(np.mean(per_class_recall)), per_class_recall


def _safe_binary_auc(truth: np.ndarray, scores: np.ndarray) -> float:
    if truth.min() == truth.max():
        return float("nan")
    try:
        return float(roc_auc_score(truth, scores))
    except ValueError:
        return float("nan")


def _safe_average_precision(truth: np.ndarray, scores: np.ndarray) -> float:
    if truth.min() == truth.max():
        return float("nan")
    try:
        return float(average_precision_score(truth, scores))
    except ValueError:
        return float("nan")


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return float(numerator / denominator)
