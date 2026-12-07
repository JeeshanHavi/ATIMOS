"""Dataset discovery and PyTorch data loaders for labelled AMIMM spectra.

Expected layout (mirrors ATICM)::

    data/processed/spectral/
    ├── train/
    │   ├── olivine/
    │   │   └── spectrum_001.csv
    │   └── pyroxene/
    │       └── spectrum_002.csv
    └── val/          (optional; deterministic split is created if absent)

Each ``.csv`` file holds one spectrum: a header row with band column names
(``b001`` ... ``bNNN``) followed by a single data row of reflectance values.

TODO(amimm-format): confirm the authoritative spectral format before relying
on this layout; ENVI/PDS products may replace per-spectrum CSVs.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from .config import DataConfig
from .preprocessing import build_spectrum_transform

SPECTRUM_SUFFIXES = frozenset({".csv"})


class SpectralDatasetError(ValueError):
    """Raised when a labelled spectral directory cannot be used for training."""


@dataclass(frozen=True)
class SpectrumRecord:
    path: Path
    label: int


class SpectralDataset(Dataset[tuple[torch.Tensor, int]]):
    """A labelled reflectance-spectrum dataset with explicit records."""

    def __init__(
        self,
        records: Sequence[SpectrumRecord],
        transform: Callable | None = None,
    ) -> None:
        if not records:
            raise SpectralDatasetError("The dataset split contains no spectrum files.")
        self.records = tuple(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def _read_values(self, path: Path) -> list[float]:
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = [row for row in csv.reader(stream) if any(cell.strip() for cell in row)]
        except OSError as error:
            raise RuntimeError(f"Unable to read spectrum file: {path}") from error
        if len(rows) != 2:
            raise RuntimeError(
                f"{path} must contain exactly a header row and one data row."
            )
        try:
            return [float(cell) for cell in rows[1]]
        except ValueError as error:
            raise RuntimeError(f"Non-numeric band value in {path}") from error

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        if self.transform is None:
            raise RuntimeError("No spectrum transform was configured for this dataset.")
        return self.transform(self._read_values(record.path)), record.label


@dataclass(frozen=True)
class DatasetBundle:
    """The discovered dataset and the class ordering stored in checkpoints."""

    train: SpectralDataset
    validation: SpectralDataset
    class_names: tuple[str, ...]


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    validation: DataLoader


def _spectrum_paths(class_directory: Path) -> list[Path]:
    return sorted(
        path
        for path in class_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SPECTRUM_SUFFIXES
    )


def _records_from_directory(
    directory: Path, class_names: Sequence[str]
) -> list[SpectrumRecord]:
    class_to_index = {name: index for index, name in enumerate(class_names)}
    records: list[SpectrumRecord] = []
    for class_name in class_names:
        class_directory = directory / class_name
        records.extend(
            SpectrumRecord(path=path, label=class_to_index[class_name])
            for path in _spectrum_paths(class_directory)
        )
    return records


def _require_spectra_for_every_class(
    records: Sequence[SpectrumRecord], class_names: Sequence[str], split_name: str
) -> None:
    present_labels = {record.label for record in records}
    missing = [name for index, name in enumerate(class_names) if index not in present_labels]
    if missing:
        raise SpectralDatasetError(
            f"{split_name} has no spectrum files for class(es): {', '.join(missing)}."
        )


def _class_names(directory: Path) -> tuple[str, ...]:
    if not directory.is_dir():
        raise SpectralDatasetError(f"Dataset directory does not exist: {directory}")
    names = tuple(sorted(path.name for path in directory.iterdir() if path.is_dir()))
    if len(names) < 2:
        raise SpectralDatasetError(
            f"{directory} must contain at least two class directories with spectra."
        )
    return names


def _stratified_split(
    records: Sequence[SpectrumRecord],
    class_count: int,
    fraction: float,
    seed: int,
) -> tuple[list[SpectrumRecord], list[SpectrumRecord]]:
    generator = torch.Generator().manual_seed(seed)
    training: list[SpectrumRecord] = []
    validation: list[SpectrumRecord] = []
    for label in range(class_count):
        class_records = [record for record in records if record.label == label]
        if len(class_records) < 2:
            raise SpectralDatasetError(
                "Each class needs at least two spectra when no validation directory is supplied."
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

        data/spectral/train/olivine/spectrum_001.csv
        data/spectral/val/olivine/spectrum_001.csv

    or::

        data/spectral/olivine/spectrum_001.csv

    The second layout receives a deterministic per-class validation split.
    """

    config.validate()
    root = config.root.expanduser().resolve()
    train_directory = root / "train" if (root / "train").is_dir() else root
    class_names = _class_names(train_directory)
    train_records = _records_from_directory(train_directory, class_names)
    if not train_records:
        raise SpectralDatasetError(f"No spectrum files found in {train_directory}.")
    _require_spectra_for_every_class(train_records, class_names, "train")

    validation_directory = root / "val"
    if validation_directory.is_dir():
        validation_names = _class_names(validation_directory)
        if validation_names != class_names:
            raise SpectralDatasetError(
                "train and val must contain exactly the same class-directory names."
            )
        validation_records = _records_from_directory(validation_directory, class_names)
        if not validation_records:
            raise SpectralDatasetError(
                f"No spectrum files found in {validation_directory}."
            )
        _require_spectra_for_every_class(validation_records, class_names, "val")
    else:
        train_records, validation_records = _stratified_split(
            train_records, len(class_names), config.validation_fraction, config.seed
        )

    transform = build_spectrum_transform(config.band_count)
    return DatasetBundle(
        train=SpectralDataset(train_records, transform),
        validation=SpectralDataset(validation_records, transform),
        class_names=class_names,
    )


def build_dataloaders(bundle: DatasetBundle, config: DataConfig) -> DataLoaders:
    """Build reproducible data loaders for spectral batches."""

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
