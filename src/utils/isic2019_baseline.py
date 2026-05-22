from __future__ import annotations

from pathlib import Path


ISIC2019_BASELINE_CONFIGS: dict[str, str] = {
    "resnet50": "configs/experiment/isic2019_resnet50_ce.yaml",
    "efficientnet_v2_s": "configs/experiment/isic2019_efficientnet_v2_s_ce.yaml",
    "convnext_tiny": "configs/experiment/isic2019_convnext_tiny_ce.yaml",
    "swin_v2_t": "configs/experiment/isic2019_swin_v2_t_ce.yaml",
}

ISIC2019_METHODS = ("ce", "label_smoothing_ce", "focal_ce", "class_balanced_ce", "graph_soft", "graph_logit", "slgr")


def get_isic2019_baseline_config(backbone: str) -> str:
    if backbone not in ISIC2019_BASELINE_CONFIGS:
        supported = ", ".join(sorted(ISIC2019_BASELINE_CONFIGS))
        raise ValueError(f"Unsupported ISIC2019 backbone '{backbone}'. Supported: {supported}")
    return ISIC2019_BASELINE_CONFIGS[backbone]


def resolve_isic2019_graph_confusion_csv(backbone: str, graph_confusion_csv: str | None = None) -> str:
    if graph_confusion_csv:
        return graph_confusion_csv
    candidates = [
        Path(f"outputs/graphs/isic2019_{backbone}_ce/average_confusion.csv"),
        Path(f"outputs/graphs/isic2019_{backbone}_class_balanced_ce/average_confusion.csv"),
        Path(f"outputs/runs/isic2019_{backbone}_class_balanced_ce_seed42/val_confusion_best.csv"),
        Path(f"outputs/runs/isic2019_{backbone}_ce_seed42/val_confusion_best.csv"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[-1])
