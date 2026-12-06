"""Dataset discovery and PyTorch data loaders for AGSOM observation pairs.

Expected layout (mirrors ATICM/AMIMM class-directory convention)::

    data/processed/observations/
    ├── train/
    │   ├── dust_migration/
    │   │   └── pair_001/
    │   │       ├── before.png
    │   │       └── after.png
    │   └── no_change/
    │       └── pair_002/
    │           ├── before.png
    │           └── after.png
    └── val/            (optional; deterministic split is created if absent)
        └── ...

Each pair directory must contain exactly one ``before`` image and one
``after`` image (any supported raster suffix). The parent directory name is
the change-event class label and must match ``configs/change_events.json``.

TODO(agsom-format):
- Replace PNG pairs with co-registered PDS/SPICE products once real
  repeat-observation data exists.
- Add per-pixel change-map labels and sequence (>2 observation) support.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import DataConfig
from .preprocessing import build_pair_transform

SUPPORTED_IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"})
BEFORE_NAME = "before"
AFTER_NAME = "after"


class ObservationPairError(ValueError):
    """Raised when an observation-pair directory cannot be used for training."""


@dataclass(frozen=True)
class ObservationPair:
    """One before/after observation pair and its change-event label."""

    pair_id: str
    before_path: Path
    after_path: Path
    label: int


class ObservationPairDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    """A labelled dataset of before/after observation pairs."""

    def __init__(
        self,
        pairs: Sequence[ObservationPair],
        transform: Callable | None = None,
    ) -> None:
        if not pairs:
            raise ObservationPairError("The dataset split contains no observation pairs.")
        self.pairs = tuple(pairs)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _load_rgb(path: Path, transform) -> torch.Tensor:
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Unable to decode image: {path}") from error
        if transform is None:
            raise RuntimeError("No image transform was configured for this dataset.")
        return transform(image)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        pair = self.pairs[index]
        before = self._load_rgb(pair.before_path, self.transform)
        after = self._load_rgb(pair.after_path, self.transform)
        return before, after, pair.label


@dataclass(frozen=True)
class DatasetBundle:
    """The discovered pair dataset and the class ordering stored in checkpoints."""

    train: ObservationPairDataset
    validation: ObservationPairDataset
    class_names: tuple[str, ...]


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    validation: DataLoader


def _find_role_image(directory: Path, role: str) -> Path | None:
    """Return the single image in ``directory`` named ``<role>.<ext>``."""

    matches = sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        and path.stem.lower() == role
    )
    if len(matches) > 1:
        raise ObservationPairError(
            f"Pair directory {directory} contains multiple '{role}' images."
        )
    return matches[0] if matches else None


def _pairs_from_directory(directory: Path, class_names: Sequence[str]) -> list[ObservationPair]:
    class_to_index = {name: index for index, name in enumerate(class_names)}
    pairs: list[ObservationPair] = []
    for class_name in class_names:
        class_directory = directory / class_name
        if not class_directory.is_dir():
            continue
        for pair_directory in sorted(path for path in class_directory.iterdir() if path.is_dir()):
            before_path = _find_role_image(pair_directory, BEFORE_NAME)
            after_path = _find_role_image(pair_directory, AFTER_NAME)
            if before_path is None or after_path is None:
                raise ObservationPairError(
                    f"Pair directory {pair_directory} must contain exactly one "
                    f"'{BEFORE_NAME}' and one '{AFTER_NAME}' image."
                )
            pairs.append(
                ObservationPair(
                    pair_id=pair_directory.name,
                    before_path=before_path,
                    after_path=after_path,
                    label=class_to_index[class_name],
                )
            )
    return pairs


def _require_pairs_for_every_class(
    pairs: Sequence[ObservationPair], class_names: Sequence[str], split_name: str
) -> None:
    present_labels = {pair.label for pair in pairs}
    missing = [name for index, name in enumerate(class_names) if index not in present_labels]
    if missing:
        raise ObservationPairError(
            f"{split_name} has no observation pairs for class(es): {', '.join(missing)}."
        )


def _class_names(directory: Path) -> tuple[str, ...]:
    if not directory.is_dir():
        raise ObservationPairError(f"Dataset directory does not exist: {directory}")
    names = tuple(sorted(path.name for path in directory.iterdir() if path.is_dir()))
    if len(names) < 2:
        raise ObservationPairError(
            f"{directory} must contain at least two class directories with pairs."
        )
    return names


def _stratified_split(
    pairs: Sequence[ObservationPair],
    class_count: int,
    fraction: float,
    seed: int,
) -> tuple[list[ObservationPair], list[ObservationPair]]:
    generator = torch.Generator().manual_seed(seed)
    training: list[ObservationPair] = []
    validation: list[ObservationPair] = []
    for label in range(class_count):
        class_pairs = [pair for pair in pairs if pair.label == label]
        if len(class_pairs) < 2:
            raise ObservationPairError(
                "Each class needs at least two pairs when no validation directory is supplied."
            )
        indices = torch.randperm(len(class_pairs), generator=generator).tolist()
        validation_count = max(1, round(len(class_pairs) * fraction))
        validation_count = min(validation_count, len(class_pairs) - 1)
        validation_indices = set(indices[:validation_count])
        for index, pair in enumerate(class_pairs):
            (validation if index in validation_indices else training).append(pair)
    return training, validation


def discover_dataset(config: DataConfig) -> DatasetBundle:
    """Discover either ``train/`` + ``val/`` or a single class-directory set."""

    config.validate()
    root = config.root.expanduser().resolve()
    train_directory = root / "train" if (root / "train").is_dir() else root
    class_names = _class_names(train_directory)
    train_pairs = _pairs_from_directory(train_directory, class_names)
    if not train_pairs:
        raise ObservationPairError(f"No observation pairs found in {train_directory}.")
    _require_pairs_for_every_class(train_pairs, class_names, "train")

    validation_directory = root / "val"
    if validation_directory.is_dir():
        validation_names = _class_names(validation_directory)
        if validation_names != class_names:
            raise ObservationPairError(
                "train and val must contain exactly the same class-directory names."
            )
        validation_pairs = _pairs_from_directory(validation_directory, class_names)
        if not validation_pairs:
            raise ObservationPairError(
                f"No observation pairs found in {validation_directory}."
            )
        _require_pairs_for_every_class(validation_pairs, class_names, "val")
    else:
        train_pairs, validation_pairs = _stratified_split(
            train_pairs, len(class_names), config.validation_fraction, config.seed
        )

    transform = build_pair_transform(config.image_size)
    return DatasetBundle(
        train=ObservationPairDataset(train_pairs, transform),
        validation=ObservationPairDataset(validation_pairs, transform),
        class_names=class_names,
    )


def build_dataloaders(bundle: DatasetBundle, config: DataConfig) -> DataLoaders:
    """Build reproducible data loaders yielding ``(before, after, label)``."""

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
