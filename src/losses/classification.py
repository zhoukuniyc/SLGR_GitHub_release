from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.nn as nn

from .graph_utils import confusion_to_adjacency, prepare_label_graph, row_normalize


def build_loss(
    loss_config: dict,
    task_type: str,
    train_targets: np.ndarray | None = None,
    class_names: list[str] | tuple[str, ...] | None = None,
) -> nn.Module:
    loss_name = loss_config.get("name", "auto")
    if loss_name == "auto":
        loss_name = "ce" if task_type == "single_label" else "bce"

    if loss_name == "ce":
        label_smoothing = float(loss_config.get("label_smoothing", 0.0))
        class_weighting = loss_config.get("class_weighting", "none")

        class_weights = None
        if class_weighting != "none":
            if train_targets is None:
                raise ValueError("train_targets are required when class weighting is enabled.")
            class_weights = _build_single_label_class_weights(
                train_targets,
                class_weighting,
                loss_config,
                class_names=class_names,
            )
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    if loss_name == "focal":
        if task_type != "single_label":
            raise ValueError("Focal loss is currently implemented for single-label classification only.")

        label_smoothing = float(loss_config.get("label_smoothing", 0.0))
        class_weighting = loss_config.get("class_weighting", "none")
        class_weights = None
        if class_weighting != "none":
            if train_targets is None:
                raise ValueError("train_targets are required when class weighting is enabled.")
            class_weights = _build_single_label_class_weights(
                train_targets,
                class_weighting,
                loss_config,
                class_names=class_names,
            )
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

        return FocalCrossEntropyLoss(
            gamma=float(loss_config.get("focal_gamma", 2.0)),
            class_weights=class_weights,
            label_smoothing=label_smoothing,
        )

    if loss_name in {"slgr", "graph_soft", "graph_logit"}:
        if task_type != "single_label":
            raise ValueError("SLGR is currently implemented for single-label classification only.")
        if train_targets is None:
            raise ValueError("train_targets are required for SLGR.")

        class_weighting = loss_config.get("class_weighting", "none")
        class_weights = None
        if class_weighting != "none":
            class_weights = _build_single_label_class_weights(
                train_targets,
                class_weighting,
                loss_config,
                class_names=class_names,
            )
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

        use_graph_soft = loss_name in {"slgr", "graph_soft"} and bool(loss_config.get("use_graph_soft", True))
        use_graph_logit = loss_name in {"slgr", "graph_logit"} and bool(loss_config.get("use_graph_logit", True))
        graph_soft_adjacency = (
            _build_label_graph(
                loss_config=loss_config,
                train_targets=train_targets,
                class_names=list(class_names or []),
                branch_prefix="graph_soft",
            )
            if use_graph_soft
            else None
        )
        graph_logit_adjacency = (
            _build_label_graph(
                loss_config=loss_config,
                train_targets=train_targets,
                class_names=list(class_names or []),
                branch_prefix="graph_logit",
            )
            if use_graph_logit
            else None
        )
        graph_repulsion_lambda = float(loss_config.get("graph_repulsion_lambda", 0.0))
        use_graph_repulsion = loss_name == "slgr" and bool(
            loss_config.get("use_graph_repulsion", graph_repulsion_lambda > 0.0)
        )
        graph_repulsion_adjacency = (
            _build_label_graph(
                loss_config=loss_config,
                train_targets=train_targets,
                class_names=list(class_names or []),
                branch_prefix="graph_repulsion",
            )
            if use_graph_repulsion
            else None
        )
        graph_soft_class_weights = _build_optional_graph_class_weights(
            strategy=str(loss_config.get("graph_soft_class_scaling", "none")),
            inherited_class_weights=class_weights,
            train_targets=train_targets,
            loss_config=loss_config,
            class_names=list(class_names or []),
            power_key="graph_soft_class_scaling_power",
            inherit_error_message="graph_soft_class_scaling=inherit requires loss.class_weighting to be enabled.",
        )
        graph_soft_class_weights = _apply_class_multipliers(
            weights=graph_soft_class_weights,
            spec=loss_config.get("graph_soft_class_multipliers", None),
            class_names=list(class_names or []),
            num_classes=len(class_names or []) or int(np.max(train_targets)) + 1,
            normalize=bool(loss_config.get("graph_soft_class_multipliers_normalize", True)),
        )
        graph_logit_class_scaling = str(loss_config.get("graph_logit_class_scaling", "none"))
        graph_logit_class_weights = None
        if graph_logit_class_scaling != "none":
            if graph_logit_class_scaling == "inherit":
                if class_weights is None:
                    raise ValueError("graph_logit_class_scaling=inherit requires loss.class_weighting to be enabled.")
                graph_logit_class_weights = class_weights.detach().cpu().numpy()
            else:
                graph_logit_class_weights = _build_single_label_class_weights(
                    train_targets,
                    graph_logit_class_scaling,
                    loss_config,
                    class_names=class_names,
                )
            graph_logit_class_scaling_power = float(loss_config.get("graph_logit_class_scaling_power", 1.0))
            if graph_logit_class_scaling_power <= 0.0:
                raise ValueError("graph_logit_class_scaling_power must be positive.")
            graph_logit_class_weights = np.power(graph_logit_class_weights, graph_logit_class_scaling_power)
            graph_logit_class_weights = _normalize_weights(graph_logit_class_weights)
        graph_logit_class_weights = _apply_class_multipliers(
            weights=graph_logit_class_weights,
            spec=loss_config.get("graph_logit_class_multipliers", None),
            class_names=list(class_names or []),
            num_classes=len(class_names or []) or int(np.max(train_targets)) + 1,
            normalize=bool(loss_config.get("graph_logit_class_multipliers_normalize", True)),
        )
        graph_repulsion_class_weights = _build_optional_graph_class_weights(
            strategy=str(loss_config.get("graph_repulsion_class_scaling", "none")),
            inherited_class_weights=class_weights,
            train_targets=train_targets,
            loss_config=loss_config,
            class_names=list(class_names or []),
            power_key="graph_repulsion_class_scaling_power",
            inherit_error_message="graph_repulsion_class_scaling=inherit requires loss.class_weighting to be enabled.",
        )
        graph_repulsion_class_weights = _apply_class_multipliers(
            weights=graph_repulsion_class_weights,
            spec=loss_config.get("graph_repulsion_class_multipliers", None),
            class_names=list(class_names or []),
            num_classes=len(class_names or []) or int(np.max(train_targets)) + 1,
            normalize=bool(loss_config.get("graph_repulsion_class_multipliers_normalize", True)),
        )

        return StructuredLabelGraphRegularizationLoss(
            graph_soft_adjacency=None
            if graph_soft_adjacency is None
            else torch.tensor(graph_soft_adjacency, dtype=torch.float32),
            graph_logit_adjacency=None
            if graph_logit_adjacency is None
            else torch.tensor(graph_logit_adjacency, dtype=torch.float32),
            graph_repulsion_adjacency=None
            if graph_repulsion_adjacency is None
            else torch.tensor(graph_repulsion_adjacency, dtype=torch.float32),
            alpha=float(loss_config.get("graph_soft_alpha", loss_config.get("alpha", 0.1))),
            graph_soft_end_alpha=loss_config.get("graph_soft_end_alpha", None),
            graph_soft_decay_start_epoch=loss_config.get("graph_soft_decay_start_epoch", None),
            graph_soft_decay_epochs=int(loss_config.get("graph_soft_decay_epochs", 0)),
            graph_soft_gate=str(loss_config.get("graph_soft_gate", "none")),
            graph_soft_gate_gamma=float(loss_config.get("graph_soft_gate_gamma", 1.0)),
            graph_soft_gate_floor=float(loss_config.get("graph_soft_gate_floor", 0.0)),
            graph_soft_gate_threshold=float(loss_config.get("graph_soft_gate_threshold", 0.0)),
            detach_graph_soft_gate=bool(loss_config.get("graph_soft_gate_detach", True)),
            logit_lambda=float(loss_config.get("graph_logit_lambda", loss_config.get("lambda_logit", 0.02))),
            tau=float(loss_config.get("graph_logit_tau", loss_config.get("tau", 2.0))),
            logit_warmup_epochs=int(loss_config.get("graph_logit_warmup_epochs", 0)),
            logit_ramp_epochs=int(loss_config.get("graph_logit_ramp_epochs", 0)),
            detach_smoothed_target=bool(loss_config.get("graph_logit_detach_target", True)),
            logit_gate=str(loss_config.get("graph_logit_gate", "none")),
            logit_gate_gamma=float(loss_config.get("graph_logit_gate_gamma", 1.0)),
            logit_gate_threshold=float(loss_config.get("graph_logit_gate_threshold", 0.0)),
            logit_target_anchor=float(loss_config.get("graph_logit_target_anchor", 0.0)),
            logit_preserve_target=bool(loss_config.get("graph_logit_preserve_target", False)),
            logit_neighbor_only=bool(loss_config.get("graph_logit_neighbor_only", False)),
            logit_soft_coord_strength=float(loss_config.get("graph_logit_soft_coord_strength", 0.0)),
            detach_logit_gate=bool(loss_config.get("graph_logit_gate_detach", True)),
            repulsion_lambda=graph_repulsion_lambda,
            repulsion_margin=float(loss_config.get("graph_repulsion_margin", 0.35)),
            repulsion_warmup_epochs=int(loss_config.get("graph_repulsion_warmup_epochs", 0)),
            repulsion_ramp_epochs=int(loss_config.get("graph_repulsion_ramp_epochs", 0)),
            repulsion_gate=str(loss_config.get("graph_repulsion_gate", "none")),
            repulsion_gate_gamma=float(loss_config.get("graph_repulsion_gate_gamma", 1.0)),
            repulsion_gate_threshold=float(loss_config.get("graph_repulsion_gate_threshold", 0.0)),
            detach_repulsion_gate=bool(loss_config.get("graph_repulsion_gate_detach", True)),
            repulsion_power=float(loss_config.get("graph_repulsion_power", 1.0)),
            class_weights=class_weights,
            graph_soft_class_weights=None
            if graph_soft_class_weights is None
            else torch.tensor(graph_soft_class_weights, dtype=torch.float32),
            graph_logit_class_weights=None
            if graph_logit_class_weights is None
            else torch.tensor(graph_logit_class_weights, dtype=torch.float32),
            graph_repulsion_class_weights=None
            if graph_repulsion_class_weights is None
            else torch.tensor(graph_repulsion_class_weights, dtype=torch.float32),
            use_graph_soft=use_graph_soft,
            use_graph_logit=use_graph_logit,
            use_graph_repulsion=use_graph_repulsion,
            slgr_dual_fused_weight=float(loss_config.get("slgr_dual_fused_weight", 0.5)),
            slgr_dual_fused_graph_weight=float(loss_config.get("slgr_dual_fused_graph_weight", 0.0)),
            slgr_dual_branch_weight=float(loss_config.get("slgr_dual_branch_weight", 0.5)),
        )

    if loss_name == "bce":
        class_weighting = loss_config.get("class_weighting", "none")
        pos_weight = None
        if class_weighting != "none":
            if train_targets is None:
                raise ValueError("train_targets are required when class weighting is enabled.")
            pos_weight = _build_multi_label_pos_weight(train_targets, class_weighting)
            pos_weight = torch.tensor(pos_weight, dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    raise ValueError(f"Unsupported loss: {loss_name}")


class FocalCrossEntropyLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError("focal_gamma must be non-negative.")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0, 1).")

        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long()
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()

        if self.label_smoothing > 0.0:
            num_classes = logits.shape[1]
            one_hot = F.one_hot(targets, num_classes=num_classes).to(dtype=logits.dtype)
            smooth_targets = one_hot * (1.0 - self.label_smoothing) + self.label_smoothing / float(num_classes)
            ce_loss = -(smooth_targets * log_probs).sum(dim=1)
            pt = (smooth_targets * probs).sum(dim=1)
        else:
            target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            ce_loss = -target_log_probs
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_factor = (1.0 - pt).clamp_(0.0, 1.0).pow(self.gamma)
        loss = focal_factor * ce_loss
        if self.class_weights is not None:
            sample_weights = self.class_weights.to(device=logits.device, dtype=logits.dtype)[targets]
            loss = loss * sample_weights
        return loss.mean()


class StructuredLabelGraphRegularizationLoss(nn.Module):
    def __init__(
        self,
        graph_soft_adjacency: torch.Tensor | None,
        graph_logit_adjacency: torch.Tensor | None,
        graph_repulsion_adjacency: torch.Tensor | None = None,
        alpha: float = 0.1,
        graph_soft_end_alpha: float | None = None,
        graph_soft_decay_start_epoch: int | None = None,
        graph_soft_decay_epochs: int = 0,
        graph_soft_gate: str = "none",
        graph_soft_gate_gamma: float = 1.0,
        graph_soft_gate_floor: float = 0.0,
        graph_soft_gate_threshold: float = 0.0,
        detach_graph_soft_gate: bool = True,
        logit_lambda: float = 0.02,
        tau: float = 2.0,
        logit_warmup_epochs: int = 0,
        logit_ramp_epochs: int = 0,
        detach_smoothed_target: bool = True,
        logit_gate: str = "none",
        logit_gate_gamma: float = 1.0,
        logit_gate_threshold: float = 0.0,
        logit_target_anchor: float = 0.0,
        logit_preserve_target: bool = False,
        logit_neighbor_only: bool = False,
        logit_soft_coord_strength: float = 0.0,
        detach_logit_gate: bool = True,
        repulsion_lambda: float = 0.0,
        repulsion_margin: float = 0.35,
        repulsion_warmup_epochs: int = 0,
        repulsion_ramp_epochs: int = 0,
        repulsion_gate: str = "none",
        repulsion_gate_gamma: float = 1.0,
        repulsion_gate_threshold: float = 0.0,
        detach_repulsion_gate: bool = True,
        repulsion_power: float = 1.0,
        class_weights: torch.Tensor | None = None,
        graph_soft_class_weights: torch.Tensor | None = None,
        graph_logit_class_weights: torch.Tensor | None = None,
        graph_repulsion_class_weights: torch.Tensor | None = None,
        use_graph_soft: bool = True,
        use_graph_logit: bool = True,
        use_graph_repulsion: bool = False,
        slgr_dual_fused_weight: float = 0.5,
        slgr_dual_fused_graph_weight: float = 0.0,
        slgr_dual_branch_weight: float = 0.5,
    ) -> None:
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("graph_soft_alpha must be in [0, 1].")
        if tau <= 0.0:
            raise ValueError("graph_logit_tau must be positive.")
        if graph_soft_gate not in {"none", "entropy", "max_prob", "margin"}:
            raise ValueError("graph_soft_gate must be one of: none, entropy, max_prob, margin.")
        if graph_soft_gate_gamma <= 0.0:
            raise ValueError("graph_soft_gate_gamma must be positive.")
        if not (0.0 <= graph_soft_gate_floor <= 1.0):
            raise ValueError("graph_soft_gate_floor must be in [0, 1].")
        if not (0.0 <= graph_soft_gate_threshold < 1.0):
            raise ValueError("graph_soft_gate_threshold must be in [0, 1).")
        if logit_gate not in {"none", "entropy", "max_prob", "margin"}:
            raise ValueError("graph_logit_gate must be one of: none, entropy, max_prob, margin.")
        if logit_gate_gamma <= 0.0:
            raise ValueError("graph_logit_gate_gamma must be positive.")
        if not (0.0 <= logit_gate_threshold < 1.0):
            raise ValueError("graph_logit_gate_threshold must be in [0, 1).")
        if not (0.0 <= logit_target_anchor <= 1.0):
            raise ValueError("graph_logit_target_anchor must be in [0, 1].")
        if not (0.0 <= logit_soft_coord_strength <= 1.0):
            raise ValueError("graph_logit_soft_coord_strength must be in [0, 1].")
        if repulsion_lambda < 0.0:
            raise ValueError("graph_repulsion_lambda must be non-negative.")
        if repulsion_margin < 0.0:
            raise ValueError("graph_repulsion_margin must be non-negative.")
        if repulsion_gate not in {"none", "entropy", "max_prob", "margin"}:
            raise ValueError("graph_repulsion_gate must be one of: none, entropy, max_prob, margin.")
        if repulsion_gate_gamma <= 0.0:
            raise ValueError("graph_repulsion_gate_gamma must be positive.")
        if not (0.0 <= repulsion_gate_threshold < 1.0):
            raise ValueError("graph_repulsion_gate_threshold must be in [0, 1).")
        if repulsion_power <= 0.0:
            raise ValueError("graph_repulsion_power must be positive.")
        if slgr_dual_fused_weight < 0.0:
            raise ValueError("loss.slgr_dual_fused_weight must be non-negative.")
        if slgr_dual_fused_graph_weight < 0.0:
            raise ValueError("loss.slgr_dual_fused_graph_weight must be non-negative.")
        if slgr_dual_branch_weight < 0.0:
            raise ValueError("loss.slgr_dual_branch_weight must be non-negative.")

        end_alpha = alpha if graph_soft_end_alpha is None else float(graph_soft_end_alpha)
        if not (0.0 <= end_alpha <= 1.0):
            raise ValueError("graph_soft_end_alpha must be in [0, 1].")

        if use_graph_soft:
            if graph_soft_adjacency is None:
                raise ValueError("graph_soft_adjacency is required when Graph-Soft is enabled.")
            if graph_soft_adjacency.ndim != 2 or graph_soft_adjacency.shape[0] != graph_soft_adjacency.shape[1]:
                raise ValueError("Graph-Soft adjacency must be a square matrix.")
            graph_soft_graph = row_normalize(graph_soft_adjacency.detach().cpu().numpy())
            self.register_buffer("graph_soft_graph", torch.tensor(graph_soft_graph, dtype=torch.float32))
        else:
            self.graph_soft_graph = None

        if use_graph_logit:
            if graph_logit_adjacency is None:
                raise ValueError("graph_logit_adjacency is required when Graph-Logit is enabled.")
            if graph_logit_adjacency.ndim != 2 or graph_logit_adjacency.shape[0] != graph_logit_adjacency.shape[1]:
                raise ValueError("Graph-Logit adjacency must be a square matrix.")
            graph_logit_graph = row_normalize(graph_logit_adjacency.detach().cpu().numpy())
            self.register_buffer("graph_logit_graph", torch.tensor(graph_logit_graph, dtype=torch.float32))
        else:
            self.graph_logit_graph = None

        if use_graph_repulsion:
            if graph_repulsion_adjacency is None:
                raise ValueError("graph_repulsion_adjacency is required when graph repulsion is enabled.")
            if graph_repulsion_adjacency.ndim != 2 or graph_repulsion_adjacency.shape[0] != graph_repulsion_adjacency.shape[1]:
                raise ValueError("Graph-repulsion adjacency must be a square matrix.")
            graph_repulsion_graph = row_normalize(graph_repulsion_adjacency.detach().cpu().numpy())
            np.fill_diagonal(graph_repulsion_graph, 0.0)
            row_sums = graph_repulsion_graph.sum(axis=1, keepdims=True)
            graph_repulsion_graph = np.divide(
                graph_repulsion_graph,
                row_sums,
                out=np.zeros_like(graph_repulsion_graph, dtype=np.float64),
                where=row_sums > 0.0,
            )
            self.register_buffer("graph_repulsion_graph", torch.tensor(graph_repulsion_graph, dtype=torch.float32))
        else:
            self.graph_repulsion_graph = None

        self.alpha = float(alpha)
        self.graph_soft_end_alpha = end_alpha
        self.graph_soft_decay_start_epoch = None if graph_soft_decay_start_epoch is None else int(graph_soft_decay_start_epoch)
        self.graph_soft_decay_epochs = max(int(graph_soft_decay_epochs), 0)
        self.graph_soft_gate = str(graph_soft_gate)
        self.graph_soft_gate_gamma = float(graph_soft_gate_gamma)
        self.graph_soft_gate_floor = float(graph_soft_gate_floor)
        self.graph_soft_gate_threshold = float(graph_soft_gate_threshold)
        self.detach_graph_soft_gate = bool(detach_graph_soft_gate)
        self.logit_lambda = float(logit_lambda)
        self.tau = float(tau)
        self.logit_warmup_epochs = max(int(logit_warmup_epochs), 0)
        self.logit_ramp_epochs = max(int(logit_ramp_epochs), 0)
        self.detach_smoothed_target = bool(detach_smoothed_target)
        self.logit_gate = str(logit_gate)
        self.logit_gate_gamma = float(logit_gate_gamma)
        self.logit_gate_threshold = float(logit_gate_threshold)
        self.logit_target_anchor = float(logit_target_anchor)
        self.logit_preserve_target = bool(logit_preserve_target)
        self.logit_neighbor_only = bool(logit_neighbor_only)
        self.logit_soft_coord_strength = float(logit_soft_coord_strength)
        self.detach_logit_gate = bool(detach_logit_gate)
        self.repulsion_lambda = float(repulsion_lambda)
        self.repulsion_margin = float(repulsion_margin)
        self.repulsion_warmup_epochs = max(int(repulsion_warmup_epochs), 0)
        self.repulsion_ramp_epochs = max(int(repulsion_ramp_epochs), 0)
        self.repulsion_gate = str(repulsion_gate)
        self.repulsion_gate_gamma = float(repulsion_gate_gamma)
        self.repulsion_gate_threshold = float(repulsion_gate_threshold)
        self.detach_repulsion_gate = bool(detach_repulsion_gate)
        self.repulsion_power = float(repulsion_power)
        self.current_epoch: int | None = None
        self.use_graph_soft = bool(use_graph_soft)
        self.use_graph_logit = bool(use_graph_logit)
        self.use_graph_repulsion = bool(use_graph_repulsion)
        self.slgr_dual_fused_weight = float(slgr_dual_fused_weight)
        self.slgr_dual_fused_graph_weight = float(slgr_dual_fused_graph_weight)
        self.slgr_dual_branch_weight = float(slgr_dual_branch_weight)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None
        if graph_soft_class_weights is not None:
            self.register_buffer("graph_soft_class_weights", graph_soft_class_weights.float())
        else:
            self.graph_soft_class_weights = None
        if graph_logit_class_weights is not None:
            self.register_buffer("graph_logit_class_weights", graph_logit_class_weights.float())
        else:
            self.graph_logit_class_weights = None
        if graph_repulsion_class_weights is not None:
            self.register_buffer("graph_repulsion_class_weights", graph_repulsion_class_weights.float())
        else:
            self.graph_repulsion_class_weights = None

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def forward(self, logits: torch.Tensor | dict[str, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        if isinstance(logits, dict):
            return self._forward_dual_head(logits, targets)
        return self._forward_single_head(logits, targets)

    def _forward_single_head(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long()
        num_classes = logits.shape[1]
        one_hot = F.one_hot(targets, num_classes=num_classes).to(dtype=logits.dtype)

        soft_targets, sample_alpha, current_alpha = self._build_graph_soft_targets(
            logits=logits,
            targets=targets,
            one_hot=one_hot,
        )
        supervision_loss = self._build_supervision_loss(logits=logits, targets=targets, target_distribution=soft_targets)

        total_loss = supervision_loss
        current_logit_lambda = self._current_logit_lambda()
        if self.use_graph_logit and current_logit_lambda > 0.0:
            consistency_loss = self._build_graph_logit_consistency_loss(
                logits=logits,
                targets=targets,
                sample_alpha=sample_alpha,
                current_graph_soft_alpha=current_alpha,
            )
            total_loss = total_loss + current_logit_lambda * consistency_loss

        current_repulsion_lambda = self._current_repulsion_lambda()
        if self.use_graph_repulsion and current_repulsion_lambda > 0.0:
            repulsion_loss = self._build_graph_repulsion_loss(logits=logits, targets=targets)
            total_loss = total_loss + current_repulsion_lambda * repulsion_loss
        return total_loss

    def _forward_dual_head(self, outputs: dict[str, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        fused_logits = outputs.get("logits")
        if fused_logits is None:
            raise KeyError("Dual-head SLGR output requires a 'logits' tensor.")
        graph_soft_logits = outputs.get("graph_soft_logits", fused_logits)
        graph_logit_logits = outputs.get("graph_logit_logits", fused_logits)

        targets = targets.long()
        num_classes = fused_logits.shape[1]
        one_hot = F.one_hot(targets, num_classes=num_classes).to(dtype=fused_logits.dtype)

        total_loss = torch.zeros((), dtype=fused_logits.dtype, device=fused_logits.device)
        if self.slgr_dual_fused_weight > 0.0:
            total_loss = total_loss + self.slgr_dual_fused_weight * self._build_supervision_loss(
                logits=fused_logits,
                targets=targets,
                target_distribution=one_hot,
            )
        if self.slgr_dual_fused_graph_weight > 0.0:
            total_loss = total_loss + self.slgr_dual_fused_graph_weight * self._forward_dual_fused_graph(
                fused_logits=fused_logits,
                targets=targets,
                one_hot=one_hot,
            )

        if self.use_graph_soft:
            soft_targets, sample_alpha, current_alpha = self._build_graph_soft_targets(
                logits=graph_soft_logits,
                targets=targets,
                one_hot=one_hot.to(dtype=graph_soft_logits.dtype),
            )
            if self.slgr_dual_branch_weight > 0.0:
                total_loss = total_loss + self.slgr_dual_branch_weight * self._build_supervision_loss(
                    logits=graph_soft_logits,
                    targets=targets,
                    target_distribution=soft_targets,
                )
        else:
            sample_alpha = None
            current_alpha = 0.0

        if self.use_graph_logit:
            if self.slgr_dual_branch_weight > 0.0:
                total_loss = total_loss + self.slgr_dual_branch_weight * self._build_supervision_loss(
                    logits=graph_logit_logits,
                    targets=targets,
                    target_distribution=one_hot.to(dtype=graph_logit_logits.dtype),
                )
            current_logit_lambda = self._current_logit_lambda()
            if current_logit_lambda > 0.0:
                consistency_loss = self._build_graph_logit_consistency_loss(
                    logits=graph_logit_logits,
                    targets=targets,
                    sample_alpha=sample_alpha,
                    current_graph_soft_alpha=current_alpha,
                )
                total_loss = total_loss + current_logit_lambda * consistency_loss

        current_repulsion_lambda = self._current_repulsion_lambda()
        if self.use_graph_repulsion and current_repulsion_lambda > 0.0:
            repulsion_loss = self._build_graph_repulsion_loss(logits=fused_logits, targets=targets)
            total_loss = total_loss + current_repulsion_lambda * repulsion_loss
        return total_loss

    def _forward_dual_fused_graph(
        self,
        fused_logits: torch.Tensor,
        targets: torch.Tensor,
        one_hot: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Graph-Soft and Graph-Logit supervision to the fused SLGR output."""

        total_loss = torch.zeros((), dtype=fused_logits.dtype, device=fused_logits.device)
        sample_alpha = None
        current_alpha = 0.0

        if self.use_graph_soft:
            soft_targets, sample_alpha, current_alpha = self._build_graph_soft_targets(
                logits=fused_logits,
                targets=targets,
                one_hot=one_hot.to(dtype=fused_logits.dtype),
            )
            total_loss = total_loss + self._build_supervision_loss(
                logits=fused_logits,
                targets=targets,
                target_distribution=soft_targets,
            )

        current_logit_lambda = self._current_logit_lambda()
        if self.use_graph_logit and current_logit_lambda > 0.0:
            total_loss = total_loss + current_logit_lambda * self._build_graph_logit_consistency_loss(
                logits=fused_logits,
                targets=targets,
                sample_alpha=sample_alpha,
                current_graph_soft_alpha=current_alpha,
            )

        return total_loss

    def _build_graph_soft_targets(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        one_hot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        if not self.use_graph_soft:
            return one_hot, None, 0.0

        graph_targets = self.graph_soft_graph.to(device=logits.device, dtype=logits.dtype)[targets]
        current_alpha = self._current_graph_soft_alpha()
        graph_soft_probabilities = None
        if self.graph_soft_gate != "none":
            graph_soft_probabilities = F.softmax(logits, dim=1)
        sample_alpha = self._build_graph_soft_sample_alpha(
            current_alpha=current_alpha,
            targets=targets,
            dtype=logits.dtype,
            device=logits.device,
            probabilities=graph_soft_probabilities,
        )
        soft_targets = (1.0 - sample_alpha) * one_hot.to(dtype=logits.dtype) + sample_alpha * graph_targets
        return soft_targets, sample_alpha, current_alpha

    def _build_supervision_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        target_distribution: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        supervision_loss = -(target_distribution.to(dtype=logits.dtype) * log_probs).sum(dim=1)
        if self.class_weights is not None:
            sample_weights = self.class_weights.to(device=logits.device, dtype=logits.dtype)[targets]
            supervision_loss = supervision_loss * sample_weights
        return supervision_loss.mean()

    def _build_graph_logit_consistency_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_alpha: torch.Tensor | None,
        current_graph_soft_alpha: float,
    ) -> torch.Tensor:
        graph = self.graph_logit_graph.to(device=logits.device, dtype=logits.dtype)
        probabilities = F.softmax(logits / self.tau, dim=1)
        smoothed_probabilities = torch.matmul(probabilities, graph).clamp_min(1e-8)
        if self.logit_target_anchor > 0.0:
            target_graph = graph[targets]
            smoothed_probabilities = (
                (1.0 - self.logit_target_anchor) * smoothed_probabilities
                + self.logit_target_anchor * target_graph
            )
        if self.logit_neighbor_only or self.logit_preserve_target:
            smoothed_probabilities = self._refine_logit_target_distribution(
                probabilities=probabilities,
                smoothed_probabilities=smoothed_probabilities,
                targets=targets,
                graph=graph,
            )
        smoothed_probabilities = self._normalize_distribution(smoothed_probabilities)
        if self.detach_smoothed_target:
            smoothed_probabilities = smoothed_probabilities.detach()
        consistency_loss = F.kl_div(
            probabilities.clamp_min(1e-8).log(),
            smoothed_probabilities,
            reduction="none",
        ).sum(dim=1)

        sample_scaling = self._build_logit_sample_scaling(
            probabilities=probabilities,
            targets=targets,
            dtype=logits.dtype,
            device=logits.device,
            sample_alpha=sample_alpha,
            current_graph_soft_alpha=current_graph_soft_alpha,
        )
        return (consistency_loss * sample_scaling).mean()

    def _build_logit_sample_scaling(
        self,
        probabilities: torch.Tensor,
        targets: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
        sample_alpha: torch.Tensor | None = None,
        current_graph_soft_alpha: float = 0.0,
    ) -> torch.Tensor:
        sample_scaling = torch.ones(probabilities.shape[0], dtype=dtype, device=device)

        if self.logit_gate != "none":
            gate = self._build_logit_gate(probabilities)
            if self.detach_logit_gate:
                gate = gate.detach()
            sample_scaling = sample_scaling * gate.to(dtype=dtype, device=device)

        if self.graph_logit_class_weights is not None:
            class_scaling = self.graph_logit_class_weights.to(device=device, dtype=dtype)[targets]
            sample_scaling = sample_scaling * class_scaling

        if (
            sample_alpha is not None
            and self.logit_soft_coord_strength > 0.0
            and current_graph_soft_alpha > 0.0
        ):
            normalized_alpha = (sample_alpha.squeeze(1) / float(current_graph_soft_alpha)).clamp_(0.0, 1.0)
            coordination = 1.0 - self.logit_soft_coord_strength * normalized_alpha.to(dtype=dtype, device=device)
            sample_scaling = sample_scaling * coordination.clamp_(0.0, 1.0)

        return sample_scaling

    def _build_graph_repulsion_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        graph = self.graph_repulsion_graph.to(device=logits.device, dtype=logits.dtype)
        neighbor_weights = graph[targets]
        target_logits = logits.gather(1, targets.unsqueeze(1))
        margin_violation = F.relu(logits - target_logits + self.repulsion_margin)
        repulsion = (margin_violation * neighbor_weights).sum(dim=1)

        if not np.isclose(self.repulsion_power, 1.0):
            repulsion = repulsion.pow(self.repulsion_power)

        sample_scaling = torch.ones(logits.shape[0], dtype=logits.dtype, device=logits.device)
        if self.repulsion_gate != "none":
            probabilities = F.softmax(logits, dim=1)
            gate = self._build_uncertainty_gate(
                probabilities=probabilities,
                gate_type=self.repulsion_gate,
                gate_gamma=self.repulsion_gate_gamma,
                gate_threshold=self.repulsion_gate_threshold,
            )
            if self.detach_repulsion_gate:
                gate = gate.detach()
            sample_scaling = sample_scaling * gate.to(dtype=logits.dtype, device=logits.device)

        if self.graph_repulsion_class_weights is not None:
            class_scaling = self.graph_repulsion_class_weights.to(device=logits.device, dtype=logits.dtype)[targets]
            sample_scaling = sample_scaling * class_scaling

        return (repulsion * sample_scaling).mean()

    def _build_graph_soft_sample_alpha(
        self,
        current_alpha: float,
        targets: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
        probabilities: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sample_alpha = torch.full((targets.shape[0], 1), float(current_alpha), dtype=dtype, device=device)
        if self.graph_soft_gate != "none":
            if probabilities is None:
                raise ValueError("graph_soft probabilities are required when graph_soft_gate is enabled.")
            gate = self._build_graph_soft_gate(probabilities)
            if self.detach_graph_soft_gate:
                gate = gate.detach()
            sample_alpha = sample_alpha * gate.to(dtype=dtype, device=device).unsqueeze(1)
        if self.graph_soft_class_weights is None:
            return sample_alpha

        class_scaling = self.graph_soft_class_weights.to(device=device, dtype=dtype)[targets].unsqueeze(1)
        sample_alpha = sample_alpha * class_scaling
        return sample_alpha.clamp_(0.0, 1.0)

    def _build_graph_soft_gate(self, probabilities: torch.Tensor) -> torch.Tensor:
        gate = self._build_uncertainty_gate(
            probabilities=probabilities,
            gate_type=self.graph_soft_gate,
            gate_gamma=self.graph_soft_gate_gamma,
            gate_threshold=self.graph_soft_gate_threshold,
        )
        if self.graph_soft_gate_floor > 0.0:
            gate = self.graph_soft_gate_floor + (1.0 - self.graph_soft_gate_floor) * gate
        return gate.clamp_(0.0, 1.0)

    def _build_logit_gate(self, probabilities: torch.Tensor) -> torch.Tensor:
        return self._build_uncertainty_gate(
            probabilities=probabilities,
            gate_type=self.logit_gate,
            gate_gamma=self.logit_gate_gamma,
            gate_threshold=self.logit_gate_threshold,
        )

    def _build_uncertainty_gate(
        self,
        probabilities: torch.Tensor,
        gate_type: str,
        gate_gamma: float,
        gate_threshold: float,
    ) -> torch.Tensor:
        probabilities = probabilities.clamp_min(1e-8)
        if gate_type == "entropy":
            entropy = -(probabilities * probabilities.log()).sum(dim=1)
            normalizer = float(np.log(probabilities.shape[1]))
            gate = entropy / max(normalizer, 1e-8)
        elif gate_type == "margin":
            if probabilities.shape[1] < 2:
                gate = torch.zeros(probabilities.shape[0], dtype=probabilities.dtype, device=probabilities.device)
            else:
                top2 = probabilities.topk(k=2, dim=1).values
                gate = 1.0 - (top2[:, 0] - top2[:, 1])
        else:
            gate = 1.0 - probabilities.max(dim=1).values

        gate = gate.clamp_(0.0, 1.0)
        if gate_threshold > 0.0:
            gate = ((gate - gate_threshold) / max(1.0 - gate_threshold, 1e-8)).clamp_(0.0, 1.0)
        if not np.isclose(gate_gamma, 1.0):
            gate = gate.pow(gate_gamma)
        return gate

    def _refine_logit_target_distribution(
        self,
        probabilities: torch.Tensor,
        smoothed_probabilities: torch.Tensor,
        targets: torch.Tensor,
        graph: torch.Tensor,
    ) -> torch.Tensor:
        num_classes = smoothed_probabilities.shape[1]
        target_one_hot = F.one_hot(targets, num_classes=num_classes).to(dtype=smoothed_probabilities.dtype)
        refined = smoothed_probabilities
        target_graph = graph[targets]

        if self.logit_neighbor_only:
            support_mask = (target_graph > 0).to(dtype=refined.dtype)
            support_mask = torch.maximum(support_mask, target_one_hot)
            refined = refined * support_mask

        target_mass = (refined * target_one_hot).sum(dim=1, keepdim=True)
        if self.logit_preserve_target:
            target_mass = probabilities.gather(1, targets.unsqueeze(1))
        target_mass = target_mass.clamp_(0.0, 1.0)

        non_target = refined * (1.0 - target_one_hot)
        non_target_sum = non_target.sum(dim=1, keepdim=True)
        fallback = target_graph * (1.0 - target_one_hot)
        fallback_sum = fallback.sum(dim=1, keepdim=True)
        normalized_non_target = torch.where(
            non_target_sum > 1e-8,
            non_target / non_target_sum.clamp_min(1e-8),
            fallback / fallback_sum.clamp_min(1e-8),
        )
        refined = normalized_non_target * (1.0 - target_mass) + target_one_hot * target_mass
        return self._normalize_distribution(refined)

    def _normalize_distribution(self, distribution: torch.Tensor) -> torch.Tensor:
        distribution = distribution.clamp_min(1e-8)
        return distribution / distribution.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def _current_logit_lambda(self) -> float:
        if self.current_epoch is None:
            return self.logit_lambda
        if self.current_epoch <= self.logit_warmup_epochs:
            return 0.0
        if self.logit_ramp_epochs <= 0:
            return self.logit_lambda
        progress = (self.current_epoch - self.logit_warmup_epochs) / float(self.logit_ramp_epochs)
        progress = min(max(progress, 0.0), 1.0)
        return self.logit_lambda * progress

    def _current_repulsion_lambda(self) -> float:
        if self.current_epoch is None:
            return self.repulsion_lambda
        if self.current_epoch <= self.repulsion_warmup_epochs:
            return 0.0
        if self.repulsion_ramp_epochs <= 0:
            return self.repulsion_lambda
        progress = (self.current_epoch - self.repulsion_warmup_epochs) / float(self.repulsion_ramp_epochs)
        progress = min(max(progress, 0.0), 1.0)
        return self.repulsion_lambda * progress

    def _current_graph_soft_alpha(self) -> float:
        if self.current_epoch is None or self.graph_soft_decay_start_epoch is None:
            return self.alpha
        if self.current_epoch <= self.graph_soft_decay_start_epoch:
            return self.alpha
        if self.graph_soft_decay_epochs <= 0:
            return self.graph_soft_end_alpha
        progress = (self.current_epoch - self.graph_soft_decay_start_epoch) / float(self.graph_soft_decay_epochs)
        progress = min(max(progress, 0.0), 1.0)
        return self.alpha + (self.graph_soft_end_alpha - self.alpha) * progress


def _build_single_label_class_weights(
    targets: np.ndarray,
    strategy: str,
    loss_config: dict,
    class_names: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    targets = np.asarray(targets, dtype=np.int64)
    num_classes = int(targets.max()) + 1
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    counts = np.clip(counts, 1.0, None)

    if strategy == "inverse_freq":
        weights = counts.sum() / counts
    elif strategy == "effective_num":
        beta = float(loss_config.get("effective_num_beta", 0.9999))
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.clip(effective_num, 1e-12, None)
    elif strategy == "graph_difficulty":
        weights = _build_graph_difficulty_weights(loss_config, class_names=list(class_names or []))
    else:
        raise ValueError(f"Unsupported class weighting strategy: {strategy}")

    return _normalize_weights(weights)


def _build_label_graph(
    loss_config: dict,
    train_targets: np.ndarray,
    class_names: list[str],
    branch_prefix: str | None = None,
) -> np.ndarray:
    graph_path = _resolve_graph_setting(loss_config, "graph_path", branch_prefix)
    if not _is_missing_graph_setting(graph_path):
        adjacency = _read_square_matrix(Path(str(graph_path)), class_names)
        return prepare_label_graph(adjacency, _build_graph_prepare_config(loss_config, branch_prefix))

    graph_confusion_csv = _resolve_graph_setting(loss_config, "graph_confusion_csv", branch_prefix)
    if not _is_missing_graph_setting(graph_confusion_csv):
        confusion = _read_square_matrix(Path(str(graph_confusion_csv)), class_names)
        adjacency = confusion_to_adjacency(
            confusion,
            direction_mix=float(_resolve_graph_setting(loss_config, "graph_direction_mix", branch_prefix) or 0.0),
        )
        return prepare_label_graph(adjacency, _build_graph_prepare_config(loss_config, branch_prefix))

    num_classes = len(class_names) if class_names else int(np.max(train_targets)) + 1
    return np.eye(num_classes, dtype=np.float64)


def _read_square_matrix(path: Path, class_names: list[str]) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Label graph source not found: {path}")

    frame = pd.read_csv(path, index_col=0)
    if class_names and set(class_names).issubset(frame.columns):
        if set(class_names).issubset(frame.index):
            frame = frame.loc[class_names, class_names]
        else:
            frame = frame[class_names]
    matrix = frame.to_numpy(dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square graph/confusion matrix at {path}, got shape {matrix.shape}.")
    return matrix


def _build_multi_label_pos_weight(targets: np.ndarray, strategy: str) -> np.ndarray:
    if strategy != "pos_weight":
        raise ValueError("For multi-label training, supported class_weighting values are 'none' and 'pos_weight'.")

    targets = np.asarray(targets, dtype=np.float64)
    positives = np.clip(targets.sum(axis=0), 1.0, None)
    negatives = np.clip(targets.shape[0] - positives, 1.0, None)
    return negatives / positives


def _build_optional_graph_class_weights(
    strategy: str,
    inherited_class_weights: torch.Tensor | None,
    train_targets: np.ndarray,
    loss_config: dict,
    class_names: list[str],
    power_key: str,
    inherit_error_message: str,
) -> np.ndarray | None:
    strategy = str(strategy)
    if strategy == "none":
        return None

    if strategy == "inherit":
        if inherited_class_weights is None:
            raise ValueError(inherit_error_message)
        weights = inherited_class_weights.detach().cpu().numpy()
    else:
        weights = _build_single_label_class_weights(
            train_targets,
            strategy,
            loss_config,
            class_names=class_names,
        )

    scaling_power = float(loss_config.get(power_key, 1.0))
    if scaling_power <= 0.0:
        raise ValueError(f"{power_key} must be positive.")
    weights = np.power(weights, scaling_power)
    return _normalize_weights(weights)


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    mean_weight = float(np.clip(weights.mean(), 1e-12, None))
    return weights / mean_weight


def _apply_class_multipliers(
    weights: np.ndarray | None,
    spec: object | None,
    class_names: list[str],
    num_classes: int,
    normalize: bool = True,
) -> np.ndarray | None:
    multipliers = _parse_class_multipliers(spec, class_names=class_names, num_classes=num_classes)
    if multipliers is None:
        return weights

    base = np.ones(num_classes, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if base.shape[0] != num_classes:
        raise ValueError(f"Expected {num_classes} class weights, got {base.shape[0]}.")

    adjusted = base * multipliers
    adjusted = np.clip(adjusted, 1e-6, None)
    return _normalize_weights(adjusted) if normalize else adjusted


def _parse_class_multipliers(
    spec: object | None,
    class_names: list[str],
    num_classes: int,
) -> np.ndarray | None:
    if spec is None:
        return None
    if isinstance(spec, str):
        text = spec.strip()
        if not text or text.lower() in {"none", "null"}:
            return None
        items = [item.strip() for item in text.split(",") if item.strip()]
    elif isinstance(spec, dict):
        items = [f"{key}:{value}" for key, value in spec.items()]
    else:
        raise ValueError("Class multipliers must be a comma-separated string or mapping.")

    multipliers = np.ones(num_classes, dtype=np.float64)
    name_to_index = {name: index for index, name in enumerate(class_names)}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid class multiplier '{item}'. Expected CLASS:VALUE.")
        key, value = [part.strip() for part in item.split(":", 1)]
        if not key:
            raise ValueError(f"Invalid class multiplier '{item}': empty class key.")
        try:
            multiplier = float(value)
        except ValueError as exc:
            raise ValueError(f"Invalid multiplier value in '{item}'.") from exc
        if multiplier <= 0.0:
            raise ValueError(f"Class multiplier for '{key}' must be positive.")

        if key in name_to_index:
            index = name_to_index[key]
        else:
            try:
                index = int(key)
            except ValueError as exc:
                raise ValueError(f"Unknown class multiplier key '{key}'. Known classes: {class_names}") from exc
            if index < 0 or index >= num_classes:
                raise ValueError(f"Class multiplier index {index} out of range for {num_classes} classes.")
        multipliers[index] = multiplier
    return multipliers


def _build_graph_difficulty_weights(loss_config: dict, class_names: list[str]) -> np.ndarray:
    graph_confusion_csv = loss_config.get("graph_confusion_csv")
    graph_path = loss_config.get("graph_path")
    if graph_confusion_csv:
        matrix = _read_square_matrix(Path(graph_confusion_csv), class_names)
    elif graph_path:
        matrix = _read_square_matrix(Path(graph_path), class_names)
    else:
        raise ValueError("graph_difficulty scaling requires loss.graph_confusion_csv or loss.graph_path.")

    matrix = np.asarray(matrix, dtype=np.float64)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums > 0.0,
    )
    recall = np.clip(np.diag(normalized), 0.0, 1.0)
    difficulty = np.clip(1.0 - recall, 1e-6, None)
    return _normalize_weights(difficulty)


def _build_graph_prepare_config(loss_config: dict, branch_prefix: str | None) -> dict[str, object]:
    config = {
        key: value
        for key, value in {
            "graph_topk": _resolve_graph_setting(loss_config, "graph_topk", branch_prefix),
            "graph_identity_weight": _resolve_graph_setting(loss_config, "graph_identity_weight", branch_prefix),
            "graph_power": _resolve_graph_setting(loss_config, "graph_power", branch_prefix),
        }.items()
        if not _is_missing_graph_setting(value)
    }
    return config


def _resolve_graph_setting(loss_config: dict, base_key: str, branch_prefix: str | None) -> object | None:
    if branch_prefix:
        branch_key = f"{branch_prefix}_{base_key.removeprefix('graph_')}"
        if branch_key in loss_config and not _is_missing_graph_setting(loss_config[branch_key]):
            return loss_config[branch_key]
    return loss_config.get(base_key)


def _is_missing_graph_setting(value: object | None) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"})
