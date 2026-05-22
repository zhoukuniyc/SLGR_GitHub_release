from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    task_type: str
    class_names: tuple[str, ...]
    primary_metric_key: str
    primary_metric_label: str
    submission_id_column: str
    official_class_names: tuple[str, ...] | None = None
    threshold: float = 0.5


ISIC2018_CLASS_NAMES = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")
ISIC2019_CLASS_NAMES = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")

DATASET_SPECS: dict[str, DatasetSpec] = {
    "isic2018": DatasetSpec(
        name="isic2018",
        task_type="single_label",
        class_names=ISIC2018_CLASS_NAMES,
        primary_metric_key="balanced_accuracy",
        primary_metric_label="Balanced Accuracy",
        submission_id_column="image",
        official_class_names=ISIC2018_CLASS_NAMES,
    ),
    "isic2019": DatasetSpec(
        name="isic2019",
        task_type="single_label",
        class_names=ISIC2019_CLASS_NAMES,
        primary_metric_key="balanced_accuracy",
        primary_metric_label="Balanced Accuracy",
        submission_id_column="image",
        official_class_names=ISIC2019_CLASS_NAMES,
    ),
}

SUPPORTED_BACKBONES = {
    "resnet50",
    "efficientnet_v2_s",
    "convnext_tiny",
    "swin_v2_t",
}

DEFAULT_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD = (0.229, 0.224, 0.225)


def get_dataset_spec(name: str) -> DatasetSpec:
    if name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {name}")
    return DATASET_SPECS[name]
