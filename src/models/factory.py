from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_V2_S_Weights,
    ResNet50_Weights,
    Swin_V2_T_Weights,
    convnext_tiny,
    efficientnet_v2_s,
    resnet50,
    swin_v2_t,
)

from src.utils.constants import SUPPORTED_BACKBONES


def resolve_slgr_logit_bias(raw_bias, class_names: list[str]) -> list[float] | None:
    if raw_bias is None or raw_bias is False:
        return None
    if isinstance(raw_bias, str):
        if raw_bias.strip().lower() in {"", "none", "null", "false"}:
            return None
        values = {class_name: 0.0 for class_name in class_names}
        for item in raw_bias.split(","):
            if not item.strip():
                continue
            if ":" not in item:
                raise ValueError("model.slgr_logit_bias string entries must use CLASS:VALUE format.")
            class_name, value = item.split(":", 1)
            class_name = class_name.strip()
            if class_name not in values:
                raise ValueError(f"Unknown class in model.slgr_logit_bias: {class_name}")
            values[class_name] = float(value)
        return [values[class_name] for class_name in class_names]
    if isinstance(raw_bias, dict):
        return [float(raw_bias.get(class_name, 0.0)) for class_name in class_names]
    if isinstance(raw_bias, (list, tuple)):
        if len(raw_bias) != len(class_names):
            raise ValueError(
                f"model.slgr_logit_bias must have {len(class_names)} values, got {len(raw_bias)}."
            )
        return [float(value) for value in raw_bias]
    raise TypeError("model.slgr_logit_bias must be a CLASS:VALUE string, mapping, list, or none.")


class DualHeadGraphClassifier(nn.Module):
    """Shared-backbone SLGR head with separate Graph-Soft and Graph-Logit branches."""

    def __init__(
        self,
        name: str,
        backbone: nn.Module,
        in_features: int,
        num_classes: int,
        seed_head: nn.Linear,
        fusion_weight: float = 0.5,
        head_jitter_std: float = 0.0,
        logit_bias: list[float] | tuple[float, ...] | None = None,
        logit_bias_eval_only: bool = False,
        logit_bias_gate: str = "none",
        logit_bias_gate_threshold: float = 0.0,
        logit_bias_gate_gamma: float = 20.0,
        logit_bias_gate_space: str = "prob",
    ) -> None:
        super().__init__()
        if not (0.0 <= fusion_weight <= 1.0):
            raise ValueError("model.slgr_fusion_weight must be in [0, 1].")
        if head_jitter_std < 0.0:
            raise ValueError("model.slgr_head_jitter_std must be non-negative.")
        if logit_bias is not None and len(logit_bias) != num_classes:
            raise ValueError("model.slgr_logit_bias length must match num_classes.")
        if logit_bias_gate not in {"none", "margin"}:
            raise ValueError("model.slgr_logit_bias_gate must be one of: none, margin.")
        if logit_bias_gate_space not in {"prob", "logit"}:
            raise ValueError("model.slgr_logit_bias_gate_space must be one of: prob, logit.")

        self.name = name
        self.fusion_weight = float(fusion_weight)
        self.logit_bias_eval_only = bool(logit_bias_eval_only)
        self.logit_bias_gate = str(logit_bias_gate)
        self.logit_bias_gate_threshold = float(logit_bias_gate_threshold)
        self.logit_bias_gate_gamma = float(logit_bias_gate_gamma)
        self.logit_bias_gate_space = str(logit_bias_gate_space)
        bias = torch.zeros(num_classes, dtype=torch.float32)
        if logit_bias is not None:
            bias = torch.tensor(logit_bias, dtype=torch.float32)
        self.register_buffer("slgr_logit_bias", bias, persistent=False)

        if name in {"efficientnet_v2_s", "convnext_tiny"}:
            self.features = backbone.features
            self.avgpool = backbone.avgpool
            self.pre_classifier = nn.Sequential(*list(backbone.classifier.children())[:-1])
        elif name == "resnet50":
            self.features = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            )
            self.avgpool = backbone.avgpool
            self.pre_classifier = nn.Flatten(1)
        else:
            raise ValueError("Dual-head SLGR is currently supported for efficientnet_v2_s, convnext_tiny, and resnet50.")

        self.graph_soft_head = nn.Linear(in_features, num_classes)
        self.graph_logit_head = nn.Linear(in_features, num_classes)
        self._copy_seed_head(seed_head)
        if head_jitter_std > 0.0:
            with torch.no_grad():
                self.graph_logit_head.weight.add_(torch.randn_like(self.graph_logit_head.weight) * head_jitter_std)
                self.graph_logit_head.bias.add_(torch.randn_like(self.graph_logit_head.bias) * head_jitter_std)

    def _copy_seed_head(self, seed_head: nn.Linear) -> None:
        with torch.no_grad():
            self.graph_soft_head.weight.copy_(seed_head.weight)
            self.graph_soft_head.bias.copy_(seed_head.bias)
            self.graph_logit_head.weight.copy_(seed_head.weight)
            self.graph_logit_head.bias.copy_(seed_head.bias)

    def _bias_gate_weight(self, logits: torch.Tensor) -> torch.Tensor:
        if self.logit_bias_gate == "none":
            return torch.ones(logits.shape[0], 1, device=logits.device, dtype=logits.dtype)
        scores = logits.softmax(dim=-1) if self.logit_bias_gate_space == "prob" else logits
        top2 = scores.topk(k=2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        if self.logit_bias_gate_gamma <= 0.0:
            weight = (margin <= self.logit_bias_gate_threshold).to(dtype=logits.dtype)
        else:
            weight = torch.sigmoid(self.logit_bias_gate_gamma * (self.logit_bias_gate_threshold - margin))
        return weight.unsqueeze(-1)

    def _apply_logit_bias(self, logits: torch.Tensor) -> torch.Tensor:
        if self.logit_bias_eval_only and self.training:
            return logits
        bias = self.slgr_logit_bias.to(device=logits.device, dtype=logits.dtype)
        if not torch.any(bias != 0):
            return logits
        gate_weight = self._bias_gate_weight(logits)
        return logits + gate_weight * bias

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.features(inputs)
        features = self.avgpool(features)
        features = self.pre_classifier(features)
        graph_soft_logits = self.graph_soft_head(features)
        graph_logit_logits = self.graph_logit_head(features)
        logits = self.fusion_weight * graph_soft_logits + (1.0 - self.fusion_weight) * graph_logit_logits
        logits = self._apply_logit_bias(logits)
        return {
            "logits": logits,
            "graph_soft_logits": graph_soft_logits,
            "graph_logit_logits": graph_logit_logits,
        }


def build_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    slgr_dual_head: bool = False,
    slgr_fusion_weight: float = 0.5,
    slgr_head_jitter_std: float = 0.0,
    slgr_logit_bias: list[float] | tuple[float, ...] | None = None,
    slgr_logit_bias_eval_only: bool = False,
    slgr_logit_bias_gate: str = "none",
    slgr_logit_bias_gate_threshold: float = 0.0,
    slgr_logit_bias_gate_gamma: float = 20.0,
    slgr_logit_bias_gate_space: str = "prob",
) -> nn.Module:
    if name not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone: {name}")

    if name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        if slgr_dual_head:
            return DualHeadGraphClassifier(
                name=name,
                backbone=model,
                in_features=in_features,
                num_classes=num_classes,
                seed_head=model.fc,
                fusion_weight=slgr_fusion_weight,
                head_jitter_std=slgr_head_jitter_std,
                logit_bias=slgr_logit_bias,
                logit_bias_eval_only=slgr_logit_bias_eval_only,
                logit_bias_gate=slgr_logit_bias_gate,
                logit_bias_gate_threshold=slgr_logit_bias_gate_threshold,
                logit_bias_gate_gamma=slgr_logit_bias_gate_gamma,
                logit_bias_gate_space=slgr_logit_bias_gate_space,
            )
        return model

    if name == "efficientnet_v2_s":
        model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT if pretrained else None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        if slgr_dual_head:
            return DualHeadGraphClassifier(
                name=name,
                backbone=model,
                in_features=in_features,
                num_classes=num_classes,
                seed_head=model.classifier[1],
                fusion_weight=slgr_fusion_weight,
                head_jitter_std=slgr_head_jitter_std,
                logit_bias=slgr_logit_bias,
                logit_bias_eval_only=slgr_logit_bias_eval_only,
                logit_bias_gate=slgr_logit_bias_gate,
                logit_bias_gate_threshold=slgr_logit_bias_gate_threshold,
                logit_bias_gate_gamma=slgr_logit_bias_gate_gamma,
                logit_bias_gate_space=slgr_logit_bias_gate_space,
            )
        return model

    if name == "convnext_tiny":
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
        if slgr_dual_head:
            return DualHeadGraphClassifier(
                name=name,
                backbone=model,
                in_features=in_features,
                num_classes=num_classes,
                seed_head=model.classifier[2],
                fusion_weight=slgr_fusion_weight,
                head_jitter_std=slgr_head_jitter_std,
                logit_bias=slgr_logit_bias,
                logit_bias_eval_only=slgr_logit_bias_eval_only,
                logit_bias_gate=slgr_logit_bias_gate,
                logit_bias_gate_threshold=slgr_logit_bias_gate_threshold,
                logit_bias_gate_gamma=slgr_logit_bias_gate_gamma,
                logit_bias_gate_space=slgr_logit_bias_gate_space,
            )
        return model

    if slgr_dual_head:
        raise ValueError("Dual-head SLGR is not implemented for swin_v2_t yet.")
    model = swin_v2_t(weights=Swin_V2_T_Weights.DEFAULT if pretrained else None)
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, num_classes)
    return model
