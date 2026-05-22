from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from src.utils.constants import DEFAULT_IMAGENET_MEAN, DEFAULT_IMAGENET_STD, DatasetSpec


def build_split_bundle(config: dict[str, Any], spec: DatasetSpec) -> tuple[pd.DataFrame, pd.DataFrame, Path, str, str]:
    if spec.name == "isic2019":
        return _build_isic2019_split_bundle(config, spec)

    split_csv = Path(config["dataset"]["split_csv"])
    split_frame = pd.read_csv(split_csv)
    split_frame = _prepare_frame(split_frame, config, spec, mode="split")

    train_frame = split_frame[split_frame["split"] == "train"].reset_index(drop=True).copy()
    val_frame = split_frame[split_frame["split"] == "val"].reset_index(drop=True).copy()
    train_frame = _apply_subset(train_frame, config, spec, subset_name="train")
    val_frame = _apply_subset(val_frame, config, spec, subset_name="val")

    image_dir = Path(config["dataset"]["image_dir"])
    image_column = str(config["dataset"].get("image_column", "image_filename"))
    id_column = str(config["dataset"].get("id_column", spec.submission_id_column))
    return train_frame, val_frame, image_dir, image_column, id_column


def build_eval_bundle(config: dict[str, Any], spec: DatasetSpec, mode: str) -> tuple[pd.DataFrame, Path, str, str]:
    if mode == "split":
        _, val_frame, image_dir, image_column, id_column = build_split_bundle(config, spec)
        return val_frame, image_dir, image_column, id_column

    if spec.name == "isic2019":
        return _build_isic2019_official_bundle(config, spec)

    ground_truth_csv = config["dataset"].get("official_ground_truth_csv")
    image_dir = config["dataset"].get("official_image_dir")
    if not ground_truth_csv or not image_dir:
        raise ValueError(
            f"Dataset '{spec.name}' requires dataset.official_ground_truth_csv and dataset.official_image_dir "
            "for mode=official_test."
        )

    frame = pd.read_csv(Path(ground_truth_csv))
    frame = _prepare_frame(frame, config, spec, mode="official")
    frame = _apply_subset(frame, config, spec, subset_name="official")

    image_column = str(config["dataset"].get("official_image_column", config["dataset"].get("image_column", "image_filename")))
    id_column = str(config["dataset"].get("official_id_column", config["dataset"].get("id_column", spec.submission_id_column)))
    return frame, Path(image_dir), image_column, id_column


def build_transforms(
    image_size: int,
    is_train: bool,
    augment_cfg: dict[str, Any] | None = None,
):
    augment_cfg = augment_cfg or {}
    random_resized_crop_scale = tuple(augment_cfg.get("random_resized_crop_scale", [0.8, 1.0]))
    color_jitter = augment_cfg.get("color_jitter", [0.2, 0.2, 0.2, 0.1])
    hflip_prob = float(augment_cfg.get("horizontal_flip_prob", 0.5))
    random_erasing_prob = float(augment_cfg.get("random_erasing_prob", 0.25))

    if is_train:
        return T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=random_resized_crop_scale),
                T.RandomHorizontalFlip(p=hflip_prob),
                T.ColorJitter(*color_jitter),
                T.ToTensor(),
                T.Normalize(mean=DEFAULT_IMAGENET_MEAN, std=DEFAULT_IMAGENET_STD),
                T.RandomErasing(p=random_erasing_prob, value="random"),
            ]
        )

    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=DEFAULT_IMAGENET_MEAN, std=DEFAULT_IMAGENET_STD),
        ]
    )


class ClassificationDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str | Path,
        image_column: str,
        id_column: str,
        spec: DatasetSpec,
        transform=None,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.image_dir = Path(image_dir)
        self.image_column = image_column
        self.id_column = id_column
        self.spec = spec
        self.transform = transform

        if image_column not in self.dataframe.columns:
            raise KeyError(f"Missing image column '{image_column}' in dataset frame.")
        if id_column not in self.dataframe.columns:
            raise KeyError(f"Missing id column '{id_column}' in dataset frame.")

        if spec.task_type == "single_label":
            self.has_targets = "label_idx" in self.dataframe.columns and self.dataframe["label_idx"].notna().all()
        else:
            self.has_targets = all(class_name in self.dataframe.columns for class_name in spec.class_names)

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.dataframe.iloc[index]
        image_path = self.image_dir / str(row[self.image_column])
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        sample = {
            "image": image,
            "sample_id": str(row[self.id_column]),
        }

        if self.has_targets:
            if self.spec.task_type == "single_label":
                sample["target"] = int(row["label_idx"])
            else:
                sample["target"] = row[list(self.spec.class_names)].to_numpy(dtype=np.float32)

        return sample


def _build_isic2019_split_bundle(config: dict[str, Any], spec: DatasetSpec) -> tuple[pd.DataFrame, pd.DataFrame, Path, str, str]:
    dataset_root = Path(config["dataset"]["dataset_root"])
    split_frame = pd.read_csv(Path(config["dataset"]["split_csv"]))
    split_frame = _prepare_frame(split_frame, config, spec, mode="split")

    train_frame = split_frame[split_frame["split"] == "train"].reset_index(drop=True).copy()
    val_frame = split_frame[split_frame["split"] == "val"].reset_index(drop=True).copy()
    train_frame = _apply_subset(train_frame, config, spec, subset_name="train")
    val_frame = _apply_subset(val_frame, config, spec, subset_name="val")
    image_dir = dataset_root / "training_input" / "ISIC_2019_Training_Input"
    return train_frame, val_frame, image_dir, "image_filename", "image"


def _build_isic2019_official_bundle(config: dict[str, Any], spec: DatasetSpec) -> tuple[pd.DataFrame, Path, str, str]:
    dataset_root = Path(config["dataset"]["dataset_root"])
    truth = pd.read_csv(dataset_root / "ISIC_2019_Test_GroundTruth.csv")
    metadata = pd.read_csv(dataset_root / "ISIC_2019_Test_Metadata.csv")
    image_dir = dataset_root / "test_input" / "ISIC_2019_Test_Input"
    filename_map = _build_filename_map(image_dir)

    frame = truth[["image"]].copy()
    frame["image_filename"] = frame["image"].map(filename_map)
    for class_name in spec.official_class_names or ():
        if class_name in truth.columns:
            frame[class_name] = truth[class_name]

    frame = _prepare_frame(frame, config, spec, mode="official")
    frame = frame.merge(metadata, on="image", how="left")
    frame = frame.merge(truth[["image", "score_weight", "validation_weight"]], on="image", how="left")
    frame = _apply_subset(frame, config, spec, subset_name="official")
    return frame, image_dir, "image_filename", "image"


def _prepare_frame(frame: pd.DataFrame, config: dict[str, Any], spec: DatasetSpec, mode: str) -> pd.DataFrame:
    frame = frame.copy()

    id_column = str(
        config["dataset"].get(
            "official_id_column" if mode == "official" else "id_column",
            spec.submission_id_column,
        )
    )

    image_column_key = "official_image_column" if mode == "official" else "image_column"
    image_column = str(config["dataset"].get(image_column_key, "image_filename"))

    filename_template_key = "official_filename_template" if mode == "official" else "filename_template"
    filename_template = str(config["dataset"].get(filename_template_key, "{id}.jpg"))

    if id_column not in frame.columns:
        raise KeyError(f"Missing id column '{id_column}' in frame for dataset '{spec.name}'.")
    if image_column not in frame.columns:
        frame[image_column] = frame[id_column].astype(str).map(lambda value: filename_template.format(id=value))

    if spec.task_type == "single_label":
        frame = _prepare_single_label_targets(frame, spec)
    else:
        frame = _prepare_multi_label_targets(frame, spec)

    return frame


def _prepare_single_label_targets(frame: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    class_names = list(spec.class_names)
    label_idx_map = {name: index for index, name in enumerate(class_names)}

    if "label_idx" in frame.columns and frame["label_idx"].notna().all():
        frame["label_idx"] = frame["label_idx"].astype(int)
        if "label_name" not in frame.columns:
            frame["label_name"] = frame["label_idx"].map({index: name for name, index in label_idx_map.items()})
        return frame

    if "label_name" in frame.columns and frame["label_name"].notna().all():
        frame["label_idx"] = frame["label_name"].map(label_idx_map)
        return frame

    available_class_columns = [class_name for class_name in class_names if class_name in frame.columns]
    if len(available_class_columns) == len(class_names):
        label_matrix = frame[class_names].to_numpy(dtype=np.float64)
        row_sums = label_matrix.sum(axis=1)
        valid_rows = np.isclose(row_sums, 1.0)
        if valid_rows.any():
            label_indices = label_matrix.argmax(axis=1).astype(int)
            frame["label_idx"] = np.nan
            frame["label_name"] = pd.Series(pd.NA, index=frame.index, dtype="object")
            frame.loc[valid_rows, "label_idx"] = label_indices[valid_rows]
            index_to_name = {index: name for name, index in label_idx_map.items()}
            frame.loc[valid_rows, "label_name"] = frame.loc[valid_rows, "label_idx"].astype(int).map(index_to_name)
        return frame

    return frame


def _prepare_multi_label_targets(frame: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    for class_name in spec.class_names:
        if class_name in frame.columns:
            frame[class_name] = frame[class_name].astype(np.float32)
    return frame


def _apply_subset(
    frame: pd.DataFrame,
    config: dict[str, Any],
    spec: DatasetSpec,
    subset_name: str,
) -> pd.DataFrame:
    dataset_cfg = config.get("dataset", {})
    subset_size = dataset_cfg.get(f"{subset_name}_subset_size")
    subset_frac = dataset_cfg.get(f"{subset_name}_subset_frac")
    frame = frame.reset_index(drop=True).copy()
    original_count = int(len(frame))
    sampling_frame = frame
    if subset_name == "official" and spec.task_type == "single_label" and "label_idx" in frame.columns:
        labeled_mask = frame["label_idx"].notna()
        if labeled_mask.any():
            sampling_frame = frame.loc[labeled_mask].reset_index(drop=True).copy()

    sampling_count = int(len(sampling_frame))
    sampling_frame.attrs.update(
        {
            "subset_name": subset_name,
            "subset_applied": False,
            "subset_original_count": original_count,
            "subset_sampling_count": sampling_count,
            "subset_selected_count": sampling_count,
        }
    )

    target_count = _resolve_subset_target_count(sampling_count, subset_size, subset_frac, subset_name=subset_name)
    if target_count is None or sampling_count == 0:
        return sampling_frame
    if target_count >= sampling_count:
        return sampling_frame

    subset_seed = int(dataset_cfg.get("subset_seed", config.get("train", {}).get("seed", 42)))
    subset_seed += {"train": 0, "val": 10_000, "official": 20_000}.get(subset_name, 30_000)
    rng = np.random.default_rng(subset_seed)

    use_class_preserving_subset = bool(dataset_cfg.get("subset_stratify", spec.task_type == "single_label"))
    if (
        use_class_preserving_subset
        and spec.task_type == "single_label"
        and "label_idx" in sampling_frame.columns
        and sampling_frame["label_idx"].notna().all()
    ):
        subset_indices = _sample_class_preserving_indices(
            sampling_frame["label_idx"].to_numpy(dtype=np.int64),
            target_count,
            rng,
        )
    else:
        subset_indices = np.sort(rng.choice(sampling_count, size=target_count, replace=False))

    subset_frame = sampling_frame.iloc[subset_indices].reset_index(drop=True).copy()
    subset_frame.attrs.update(
        {
            "subset_name": subset_name,
            "subset_applied": True,
            "subset_original_count": original_count,
            "subset_sampling_count": sampling_count,
            "subset_selected_count": int(len(subset_frame)),
        }
    )
    return subset_frame


def _resolve_subset_target_count(
    total_count: int,
    subset_size: Any,
    subset_frac: Any,
    subset_name: str,
) -> int | None:
    if subset_size is not None and subset_frac is not None:
        raise ValueError(
            f"Use only one of dataset.{subset_name}_subset_size or dataset.{subset_name}_subset_frac."
        )
    if subset_size is None and subset_frac is None:
        return None
    if total_count <= 0:
        return None

    if subset_frac is not None:
        fraction = float(subset_frac)
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"dataset.{subset_name}_subset_frac must be in (0, 1], got {fraction}.")
        return min(total_count, max(1, int(np.ceil(total_count * fraction))))

    count = int(subset_size)
    if count <= 0:
        raise ValueError(f"dataset.{subset_name}_subset_size must be positive, got {count}.")
    return min(total_count, count)


def _sample_class_preserving_indices(
    label_indices: np.ndarray,
    target_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    all_indices = np.arange(len(label_indices), dtype=np.int64)
    unique_labels = np.unique(label_indices)

    if target_count < len(unique_labels):
        return np.sort(rng.choice(all_indices, size=target_count, replace=False))

    selected_indices: list[int] = []
    for label in unique_labels:
        class_indices = all_indices[label_indices == label]
        selected_indices.append(int(rng.choice(class_indices)))

    remaining_count = target_count - len(selected_indices)
    if remaining_count > 0:
        selected_set = set(selected_indices)
        remaining_pool = np.array([index for index in all_indices if int(index) not in selected_set], dtype=np.int64)
        if remaining_count > len(remaining_pool):
            remaining_count = len(remaining_pool)
        if remaining_count > 0:
            extra_indices = rng.choice(remaining_pool, size=remaining_count, replace=False)
            selected_indices.extend(int(index) for index in extra_indices.tolist())

    return np.array(sorted(selected_indices), dtype=np.int64)


def _build_filename_map(image_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for image_path in image_dir.glob("*.jpg"):
        stem = image_path.stem
        canonical_name = stem.removesuffix("_downsampled")
        mapping[stem] = image_path.name
        mapping[canonical_name] = image_path.name
    return mapping
