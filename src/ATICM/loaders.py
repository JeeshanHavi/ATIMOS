"""Dataset discovery and PyTorch data loaders for labelled terrain images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import DataConfig
from .preprocessing.features import build_inference_transform, build_training_transform
from .preprocessing.images import to_rgb

SUPPORTED_IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"})


class DatasetLayoutError(ValueError):
    """Raised when a labelled image directory cannot be used for training."""


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int


class TerrainImageDataset(Dataset[tuple[torch.Tensor, int]]):
    """A labelled RGB image dataset with explicit, traceable records."""

    def __init__(
        self,
        records: Sequence[ImageRecord],
        transform: Callable | None = None,
    ) -> None:
        if not records:
            raise DatasetLayoutError("The dataset split contains no supported image files.")
        self.records = tuple(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        try:
            with Image.open(record.path) as source:
                image = to_rgb(source)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Unable to decode image: {record.path}") from error

        if self.transform is None:
            raise RuntimeError("No image transform was configured for this dataset.")
        return self.transform(image), record.label


@dataclass(frozen=True)
class DatasetBundle:
    """The discovered dataset and the class ordering stored in checkpoints."""

    train: TerrainImageDataset
    validation: TerrainImageDataset
    class_names: tuple[str, ...]


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    validation: DataLoader


def _image_paths(class_directory: Path) -> list[Path]:
    return sorted(
        path
        for path in class_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )


def _records_from_directory(directory: Path, class_names: Sequence[str]) -> list[ImageRecord]:
    class_to_index = {name: index for index, name in enumerate(class_names)}
    records: list[ImageRecord] = []
    for class_name in class_names:
        class_directory = directory / class_name
        records.extend(
            ImageRecord(path=path, label=class_to_index[class_name])
            for path in _image_paths(class_directory)
        )
    return records


def _require_images_for_every_class(
    records: Sequence[ImageRecord], class_names: Sequence[str], split_name: str
) -> None:
    present_labels = {record.label for record in records}
    missing = [name for index, name in enumerate(class_names) if index not in present_labels]
    if missing:
        raise DatasetLayoutError(
            f"{split_name} has no supported images for class(es): {', '.join(missing)}."
        )


def _class_names(directory: Path) -> tuple[str, ...]:
    if not directory.is_dir():
        raise DatasetLayoutError(f"Dataset directory does not exist: {directory}")
    names = tuple(sorted(path.name for path in directory.iterdir() if path.is_dir()))
    if len(names) < 2:
        raise DatasetLayoutError(
            f"{directory} must contain at least two class directories with image files."
        )
    return names


def _stratified_split(
    records: Sequence[ImageRecord], class_count: int, fraction: float, seed: int
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    generator = torch.Generator().manual_seed(seed)
    training: list[ImageRecord] = []
    validation: list[ImageRecord] = []
    for label in range(class_count):
        class_records = [record for record in records if record.label == label]
        if len(class_records) < 2:
            raise DatasetLayoutError(
                "Each class needs at least two images when no validation directory is supplied."
            )
        indices = torch.randperm(len(class_records), generator=generator).tolist()
        validation_count = max(1, round(len(class_records) * fraction))
        validation_count = min(validation_count, len(class_records) - 1)
        validation_indices = set(indices[:validation_count])
        for index, record in enumerate(class_records):
            (validation if index in validation_indices else training).append(record)
    return training, validation


def discover_dataset(config: DataConfig) -> DatasetBundle:
    """Discover either ``train/`` + ``val/`` or a single class-directory set.

    Supported layouts::

        data/terrain/train/crater/example.png
        data/terrain/val/crater/example.png

    or::

        data/terrain/crater/example.png

    The second layout receives a deterministic per-class validation split.
    """

    config.validate()
    root = config.root.expanduser().resolve()
    train_directory = root / "train" if (root / "train").is_dir() else root
    class_names = _class_names(train_directory)
    train_records = _records_from_directory(train_directory, class_names)
    if not train_records:
        raise DatasetLayoutError(f"No supported image files were found in {train_directory}.")
    _require_images_for_every_class(train_records, class_names, "train")

    validation_directory = root / "val"
    if train_directory != root and validation_directory.is_dir():
        validation_names = _class_names(validation_directory)
        if validation_names != class_names:
            raise DatasetLayoutError(
                "train and val must contain exactly the same class-directory names."
            )
        validation_records = _records_from_directory(validation_directory, class_names)
        if not validation_records:
            raise DatasetLayoutError(f"No supported image files were found in {validation_directory}.")
        _require_images_for_every_class(validation_records, class_names, "val")
    else:
        train_records, validation_records = _stratified_split(
            train_records, len(class_names), config.validation_fraction, config.seed
        )

    return DatasetBundle(
        train=TerrainImageDataset(train_records, build_training_transform(config.image_size)),
        validation=TerrainImageDataset(
            validation_records, build_inference_transform(config.image_size)
        ),
        class_names=class_names,
    )


def build_dataloaders(bundle: DatasetBundle, config: DataConfig) -> DataLoaders:
    """Build reproducible data loaders, without hidden worker processes by default."""

    loader_options = {
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if config.num_workers > 0:
        loader_options["persistent_workers"] = True
    return DataLoaders(
        train=DataLoader(bundle.train, batch_size=config.batch_size, shuffle=True, **loader_options),
        validation=DataLoader(
            bundle.validation, batch_size=config.batch_size, shuffle=False, **loader_options
        ),
    )
