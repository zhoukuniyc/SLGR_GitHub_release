from __future__ import annotations

import copy
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.datasets import ClassificationDataset, build_split_bundle, build_transforms
from src.losses import build_loss
from src.models import build_model, resolve_slgr_logit_bias
from src.utils.constants import get_dataset_spec
from src.utils.experiment import resolve_experiment_name
from src.utils.io import ensure_dir, save_json
from src.utils.metrics import build_prediction_frame, compute_dataset_metrics, confusion_to_dataframe


@dataclass
class EpochResult:
    loss: float
    metrics: dict[str, Any]
    predictions: pd.DataFrame


class Trainer:
    def __init__(self, config: dict[str, Any], logger) -> None:
        self.config = config
        self.logger = logger
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = int(config["train"]["seed"])
        self.deterministic = bool(config["train"].get("deterministic", False))

        self.dataset_spec = get_dataset_spec(config["dataset"]["name"])
        self.class_names = list(self.dataset_spec.class_names)
        self.task_type = self.dataset_spec.task_type
        self.run_dir = ensure_dir(Path(config["output_root"]) / resolve_experiment_name(config))

        train_frame, val_frame, image_dir, image_column, id_column = build_split_bundle(
            config=config,
            spec=self.dataset_spec,
        )
        self.train_frame = train_frame
        self.val_frame = val_frame
        self.image_dir = image_dir
        self.image_column = image_column
        self.id_column = id_column
        self.logger.info(
            "Loaded train=%s%s, val=%s%s",
            len(train_frame),
            _format_subset_note(train_frame),
            len(val_frame),
            _format_subset_note(val_frame),
        )

        train_transform = build_transforms(
            image_size=int(config["dataset"]["image_size"]),
            is_train=True,
            augment_cfg=config["dataset"].get("augment", {}),
        )
        val_transform = build_transforms(
            image_size=int(config["dataset"]["image_size"]),
            is_train=False,
            augment_cfg=config["dataset"].get("augment", {}),
        )

        train_dataset = ClassificationDataset(
            train_frame,
            image_dir=image_dir,
            image_column=image_column,
            id_column=id_column,
            spec=self.dataset_spec,
            transform=train_transform,
        )
        val_dataset = ClassificationDataset(
            val_frame,
            image_dir=image_dir,
            image_column=image_column,
            id_column=id_column,
            spec=self.dataset_spec,
            transform=val_transform,
        )

        if self.task_type == "single_label":
            train_targets = train_frame["label_idx"].to_numpy(dtype=np.int64)
        else:
            train_targets = train_frame[self.class_names].to_numpy(dtype=np.float32)

        train_generator = self._build_generator(offset=101)
        val_generator = self._build_generator(offset=202)
        sampler_generator = self._build_generator(offset=303)
        worker_init_fn = _seed_worker if self.deterministic else None
        train_sampler = self._build_train_sampler(train_targets, generator=sampler_generator)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=int(config["dataset"]["batch_size"]),
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=int(config["dataset"]["num_workers"]),
            pin_memory=True,
            drop_last=False,
            worker_init_fn=worker_init_fn,
            generator=train_generator,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=int(config["dataset"].get("val_batch_size", config["dataset"]["batch_size"])),
            shuffle=False,
            num_workers=int(config["dataset"]["num_workers"]),
            pin_memory=True,
            drop_last=False,
            worker_init_fn=worker_init_fn,
            generator=val_generator,
        )

        self.model = build_model(
            name=config["model"]["name"],
            num_classes=len(self.class_names),
            pretrained=bool(config["model"].get("pretrained", True)),
            slgr_dual_head=bool(config["model"].get("slgr_dual_head", False)),
            slgr_fusion_weight=float(config["model"].get("slgr_fusion_weight", 0.5)),
            slgr_head_jitter_std=float(config["model"].get("slgr_head_jitter_std", 0.0)),
            slgr_logit_bias=resolve_slgr_logit_bias(config["model"].get("slgr_logit_bias"), self.class_names),
            slgr_logit_bias_eval_only=bool(config["model"].get("slgr_logit_bias_eval_only", False)),
            slgr_logit_bias_gate=str(config["model"].get("slgr_logit_bias_gate", "none")),
            slgr_logit_bias_gate_threshold=float(config["model"].get("slgr_logit_bias_gate_threshold", 0.0)),
            slgr_logit_bias_gate_gamma=float(config["model"].get("slgr_logit_bias_gate_gamma", 20.0)),
            slgr_logit_bias_gate_space=str(config["model"].get("slgr_logit_bias_gate_space", "prob")),
        ).to(self.device)
        self._load_model_initialization()
        self._apply_parameter_freezing()

        self.loss_fn = build_loss(
            config["loss"],
            task_type=self.task_type,
            train_targets=train_targets,
            class_names=self.class_names,
        )
        self.loss_fn = self.loss_fn.to(self.device)

        trainable_parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not trainable_parameters:
            raise ValueError("No trainable model parameters remain after applying freeze settings.")
        self.optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=float(config["optimizer"]["lr"]),
            weight_decay=float(config["optimizer"]["weight_decay"]),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=int(config["train"]["epochs"]),
            eta_min=float(config["optimizer"]["min_lr"]),
        )

        self.use_amp = bool(config["train"].get("amp", True)) and self.device.type == "cuda"
        self.scaler = self._build_grad_scaler()
        requested_monitor_metric = str(config["train"].get("monitor_metric", "primary_metric"))
        self.monitor_metric = self.dataset_spec.primary_metric_key if requested_monitor_metric == "primary_metric" else requested_monitor_metric
        self.monitor_metric_display = self._resolve_monitor_metric_display_name()
        self.logger.info(
            "Dataset=%s task_type=%s primary_metric=%s (%s) early_stopping_monitor=%s",
            self.dataset_spec.name,
            self.task_type,
            self.dataset_spec.primary_metric_key,
            self.dataset_spec.primary_metric_label,
            self.monitor_metric_display,
        )

        self.best_state: dict[str, Any] | None = None
        self.best_metric = float("-inf")
        self.history: list[dict[str, Any]] = []

    def _load_model_initialization(self) -> None:
        init_checkpoint = self.config["model"].get("init_checkpoint", None)
        if init_checkpoint in {None, "", "none", "null"}:
            return

        checkpoint_path = Path(str(init_checkpoint))
        if not checkpoint_path.is_absolute():
            checkpoint_path = Path(self.config.get("project_root", Path.cwd())) / checkpoint_path
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        source_state = checkpoint.get("model", checkpoint)
        if not isinstance(source_state, dict):
            raise TypeError("model.init_checkpoint must contain a state dict or a checkpoint with key 'model'.")

        target_state = self.model.state_dict()
        adapted_state = self._adapt_initialization_state_dict(source_state, target_state)
        missing, unexpected = self.model.load_state_dict(adapted_state, strict=False)
        loaded_keys = len(adapted_state)
        self.logger.info(
            "Initialized model from %s with %s tensors; missing=%s unexpected=%s",
            checkpoint_path,
            loaded_keys,
            len(missing),
            len(unexpected),
        )

    def _adapt_initialization_state_dict(
        self,
        source_state: dict[str, torch.Tensor],
        target_state: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        adapted: dict[str, torch.Tensor] = {}

        for key, value in source_state.items():
            if key in target_state and target_state[key].shape == value.shape:
                adapted[key] = value

            if key.startswith("classifier.0."):
                mapped_key = key.replace("classifier.0.", "pre_classifier.0.", 1)
                if mapped_key in target_state and target_state[mapped_key].shape == value.shape:
                    adapted[mapped_key] = value

            if key in {"fc.weight", "fc.bias"}:
                suffix = key.split(".", maxsplit=1)[1]
                for head_name in ("graph_soft_head", "graph_logit_head"):
                    mapped_key = f"{head_name}.{suffix}"
                    if mapped_key in target_state and target_state[mapped_key].shape == value.shape:
                        adapted[mapped_key] = value

            if key.startswith("classifier.") and (key.endswith(".weight") or key.endswith(".bias")):
                suffix = key.rsplit(".", maxsplit=1)[1]
                for head_name in ("graph_soft_head", "graph_logit_head"):
                    mapped_key = f"{head_name}.{suffix}"
                    if mapped_key in target_state and target_state[mapped_key].shape == value.shape:
                        adapted[mapped_key] = value

        return adapted

    def _apply_parameter_freezing(self) -> None:
        freeze_features = bool(self.config["model"].get("freeze_feature_extractor", False))
        freeze_pre_classifier = bool(self.config["model"].get("freeze_pre_classifier", False))
        if not freeze_features and not freeze_pre_classifier:
            return

        for name, parameter in self.model.named_parameters():
            if freeze_features and name.startswith("features."):
                parameter.requires_grad = False
            if freeze_pre_classifier and name.startswith("pre_classifier."):
                parameter.requires_grad = False

        total = sum(parameter.numel() for parameter in self.model.parameters())
        trainable = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        self.logger.info(
            "Applied model freezing: freeze_feature_extractor=%s freeze_pre_classifier=%s trainable=%s/%s",
            freeze_features,
            freeze_pre_classifier,
            trainable,
            total,
        )

    def _build_generator(self, offset: int) -> torch.Generator:
        generator = torch.Generator()
        generator.manual_seed(self.seed + offset)
        return generator

    def _build_train_sampler(self, train_targets: np.ndarray, generator: torch.Generator | None = None) -> WeightedRandomSampler | None:
        sampler_name = str(self.config["dataset"].get("sampler", "none"))
        if sampler_name in {"none", "", "null"}:
            return None
        if self.task_type != "single_label":
            raise ValueError("dataset.sampler is currently supported only for single-label training.")
        if sampler_name not in {"inverse_freq", "effective_num"}:
            raise ValueError("dataset.sampler must be one of: none, inverse_freq, effective_num.")

        targets = np.asarray(train_targets, dtype=np.int64)
        counts = np.bincount(targets, minlength=len(self.class_names)).astype(np.float64)
        counts = np.clip(counts, 1.0, None)
        if sampler_name == "inverse_freq":
            class_weights = counts.sum() / counts
        else:
            beta = float(self.config["dataset"].get("sampler_effective_num_beta", 0.9999))
            effective_num = 1.0 - np.power(beta, counts)
            class_weights = (1.0 - beta) / np.clip(effective_num, 1e-12, None)

        power = float(self.config["dataset"].get("sampler_weight_power", 1.0))
        if power <= 0.0:
            raise ValueError("dataset.sampler_weight_power must be positive.")
        class_weights = np.power(class_weights, power)
        class_weights = class_weights / np.mean(class_weights)
        sample_weights = torch.tensor(class_weights[targets], dtype=torch.double)
        self.logger.info(
            "Using %s train sampler with power=%.3f and class weights=%s",
            sampler_name,
            power,
            {
                class_name: round(float(weight), 4)
                for class_name, weight in zip(self.class_names, class_weights)
            },
        )
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )

    def fit(self) -> None:
        epochs = int(self.config["train"]["epochs"])
        early_stopping_cfg = self.config["train"].get("early_stopping", {})
        early_stopping_enabled = bool(early_stopping_cfg.get("enabled", True))
        patience = int(early_stopping_cfg.get("patience", 20))
        min_delta = float(early_stopping_cfg.get("min_delta", 0.0))
        no_improve_epochs = 0

        for epoch in range(1, epochs + 1):
            self._set_loss_epoch(epoch)
            train_loss = self._train_epoch(epoch)
            val_result = self._validate_epoch(epoch)
            current_metric = float(val_result.metrics[self.monitor_metric])

            history_row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_result.loss,
                **{f"val_{key}": value for key, value in val_result.metrics.items() if isinstance(value, (int, float))},
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                "monitor_metric_key": self.monitor_metric,
                "monitor_metric_label": (
                    self.dataset_spec.primary_metric_label
                    if self.monitor_metric == self.dataset_spec.primary_metric_key
                    else self.monitor_metric
                ),
            }
            self.history.append(history_row)
            self._save_history()

            self.logger.info(
                "epoch=%s train_loss=%.4f val_loss=%.4f %s=%.4f",
                epoch,
                train_loss,
                val_result.loss,
                self.monitor_metric_display,
                current_metric,
            )

            improved = current_metric > (self.best_metric + min_delta)
            if improved:
                self.best_metric = current_metric
                self.best_state = {
                    "epoch": epoch,
                    "model": copy.deepcopy(self.model.state_dict()),
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "best_metric": self.best_metric,
                    "config": self.config,
                }
                self._save_checkpoint(self.run_dir / "best.pt", self.best_state)
                self._save_validation_artifacts(val_result, suffix="best")
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            last_state = {
                "epoch": epoch,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "best_metric": self.best_metric,
                "config": self.config,
            }
            self._save_checkpoint(self.run_dir / "last.pt", last_state)
            self.scheduler.step()

            if early_stopping_enabled and no_improve_epochs >= patience:
                self.logger.info("Early stopping triggered at epoch %s.", epoch)
                break

        if self.best_state is None:
            raise RuntimeError("Training finished without a saved best checkpoint.")

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        running_loss = 0.0
        total_samples = 0

        progress = tqdm(self.train_loader, desc=f"train {epoch}", leave=False)
        for batch in progress:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["target"].to(self.device, non_blocking=True)
            if self.task_type == "multi_label":
                targets = targets.float()

            self.optimizer.zero_grad(set_to_none=True)

            with self._autocast_context():
                outputs = self.model(images)
                loss = self.loss_fn(outputs, targets)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = images.size(0)
            running_loss += float(loss.detach().item()) * batch_size
            total_samples += batch_size
            progress.set_postfix(loss=f"{loss.detach().item():.4f}")

        return running_loss / max(total_samples, 1)

    def _validate_epoch(self, epoch: int) -> EpochResult:
        self.model.eval()
        running_loss = 0.0
        total_samples = 0

        sample_ids: list[str] = []
        targets_list: list[np.ndarray] = []
        probs_list: list[np.ndarray] = []

        with torch.no_grad():
            progress = tqdm(self.val_loader, desc=f"val {epoch}", leave=False)
            for batch in progress:
                images = batch["image"].to(self.device, non_blocking=True)
                targets = batch["target"].to(self.device, non_blocking=True)
                if self.task_type == "multi_label":
                    targets = targets.float()

                with self._autocast_context():
                    outputs = self.model(images)
                    loss = self.loss_fn(outputs, targets)

                logits = _primary_logits(outputs)
                probabilities = (
                    torch.softmax(logits, dim=1)
                    if self.task_type == "single_label"
                    else torch.sigmoid(logits)
                )
                batch_size = images.size(0)

                running_loss += float(loss.detach().item()) * batch_size
                total_samples += batch_size

                sample_ids.extend(batch["sample_id"])
                targets_list.append(targets.cpu().numpy())
                probs_list.append(probabilities.cpu().numpy())

        targets_np = np.concatenate(targets_list, axis=0)
        probs_np = np.concatenate(probs_list, axis=0)

        metrics = compute_dataset_metrics(
            dataset_name=self.dataset_spec.name,
            targets=targets_np,
            probabilities=probs_np,
            class_names=self.class_names,
        )
        metrics["loss"] = running_loss / max(total_samples, 1)
        predictions = build_prediction_frame(sample_ids, targets_np, probs_np, self.dataset_spec)
        return EpochResult(
            loss=running_loss / max(total_samples, 1),
            metrics=metrics,
            predictions=predictions,
        )

    def _save_history(self) -> None:
        history_frame = pd.DataFrame(self.history)
        history_frame.to_csv(self.run_dir / "history.csv", index=False)
        save_json(self.history, self.run_dir / "history.json")

    def _save_validation_artifacts(self, result: EpochResult, suffix: str) -> None:
        save_json(result.metrics, self.run_dir / f"val_metrics_{suffix}.json")
        result.predictions.to_csv(self.run_dir / f"val_predictions_{suffix}.csv", index=False)

        if "confusion_matrix" in result.metrics:
            confusion = np.asarray(result.metrics["confusion_matrix"], dtype=np.int64)
            confusion_to_dataframe(confusion, self.class_names).to_csv(self.run_dir / f"val_confusion_{suffix}.csv")

    def _save_checkpoint(self, path: Path, state: dict[str, Any]) -> None:
        torch.save(state, path)

    def _build_grad_scaler(self):
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            try:
                return torch.amp.GradScaler(self.device.type, enabled=self.use_amp)
            except TypeError:
                return torch.amp.GradScaler(enabled=self.use_amp)
        return torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def _autocast_context(self):
        if not self.use_amp:
            return nullcontext()
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast(device_type=self.device.type, enabled=True)
        return torch.cuda.amp.autocast(enabled=True)

    def _set_loss_epoch(self, epoch: int) -> None:
        if hasattr(self.loss_fn, "set_epoch"):
            self.loss_fn.set_epoch(epoch)

    def _resolve_monitor_metric_display_name(self) -> str:
        return self.monitor_metric


def _format_subset_note(frame: pd.DataFrame) -> str:
    if not bool(frame.attrs.get("subset_applied", False)):
        return ""
    original_count = int(frame.attrs.get("subset_original_count", len(frame)))
    subset_name = str(frame.attrs.get("subset_name", "subset"))
    return f" ({subset_name} subset from {original_count})"


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _primary_logits(outputs: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    if isinstance(outputs, dict):
        if "logits" not in outputs:
            raise KeyError("Model output dict must contain a 'logits' tensor.")
        return outputs["logits"]
    return outputs
