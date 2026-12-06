"""Manifest generation for labelled AMIMM spectral datasets.

Each spectrum is a single-spectrum CSV: header row of band names followed by
one row of reflectance values. Records capture file checksum, band count,
label, split, and any observation metadata joined from a CSV keyed on
``relative_path`` (same convention as ATICM).

TODO(amimm-format): replace per-spectrum CSV handling once the authoritative
spectral product format (ENVI/PDS) is defined.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..loaders import SPECTRUM_SUFFIXES


class SpectralManifestError(ValueError):
    """Raised when a spectral dataset or taxonomy cannot be reconciled."""


@dataclass(frozen=True)
class MineralTaxonomy:
    """The reviewed set of mineral labels accepted by an AMIMM dataset."""

    version: str
    description: str
    classes: tuple[dict[str, str], ...]

    @property
    def label_ids(self) -> tuple[str, ...]:
        return tuple(item["id"] for item in self.classes)


def load_mineral_taxonomy(path: Path) -> MineralTaxonomy:
    """Load and validate ``configs/mineral_taxonomy.json``."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SpectralManifestError(f"Taxonomy file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise SpectralManifestError(f"Taxonomy file is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise SpectralManifestError("Taxonomy must be a JSON object.")

    version = payload.get("version")
    description = payload.get("description", "")
    classes = payload.get("classes")
    if not isinstance(version, str) or not version.strip():
        raise SpectralManifestError("Taxonomy requires a non-empty string 'version'.")
    if not isinstance(description, str):
        raise SpectralManifestError("Taxonomy 'description' must be a string.")
    if not isinstance(classes, list) or len(classes) < 2:
        raise SpectralManifestError("Taxonomy requires at least two class definitions.")

    normalized: list[dict[str, str]] = []
    label_ids: set[str] = set()
    for item in classes:
        if not isinstance(item, dict):
            raise SpectralManifestError("Each taxonomy class must be a JSON object.")
        identifier = item.get("id")
        display_name = item.get("display_name")
        item_description = item.get("description", "")
        if not isinstance(identifier, str) or not identifier:
            raise SpectralManifestError("Every taxonomy class requires a non-empty string 'id'.")
        if not isinstance(display_name, str) or not display_name:
            raise SpectralManifestError(
                "Every taxonomy class requires a non-empty string 'display_name'."
            )
        if not isinstance(item_description, str):
            raise SpectralManifestError(
                f"Taxonomy description for '{identifier}' must be a string."
            )
        if identifier in label_ids:
            raise SpectralManifestError(f"Taxonomy label is duplicated: {identifier}")
        if not all(c.islower() or c.isdigit() or c == "_" for c in identifier):
            raise SpectralManifestError(
                f"Taxonomy label '{identifier}' must use lowercase letters, digits, and underscores."
            )
        label_ids.add(identifier)
        normalized.append(
            {"id": identifier, "display_name": display_name, "description": item_description}
        )
    return MineralTaxonomy(version, description, tuple(normalized))


def _spectrum_paths(directory: Path) -> list[Path]:
    return sorted(
        candidate
        for candidate in directory.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in SPECTRUM_SUFFIXES
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _band_count(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            values = next(reader, None)
    except OSError as error:
        raise SpectralManifestError(f"Unable to read spectrum file: {path}") from error
    if not header or not values or len(header) != len(values):
        raise SpectralManifestError(
            f"{path} must contain a header row and one matching data row."
        )
    return len(header)


def _metadata_index(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    try:
        stream = path.open("r", encoding="utf-8-sig", newline="")
    except FileNotFoundError as error:
        raise SpectralManifestError(f"Metadata CSV does not exist: {path}") from error
    with stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "relative_path" not in reader.fieldnames:
            raise SpectralManifestError("Metadata CSV must have a 'relative_path' column.")
        records: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            relative_path = (row.get("relative_path") or "").replace("\\", "/").strip()
            if not relative_path:
                raise SpectralManifestError(
                    f"Metadata CSV row {line_number} has an empty relative_path."
                )
            if relative_path in records:
                raise SpectralManifestError(
                    f"Metadata CSV has repeated relative_path: {relative_path}"
                )
            records[relative_path] = {
                key: value.strip()
                for key, value in row.items()
                if key != "relative_path" and value is not None and value.strip()
            }
    return records


def _dataset_splits(root: Path) -> dict[str, Path]:
    if (root / "train").is_dir():
        splits = {"train": root / "train"}
        if (root / "val").is_dir():
            splits["val"] = root / "val"
        return splits
    return {"train": root}


def build_spectral_manifest(
    dataset_root: Path,
    taxonomy: MineralTaxonomy,
    metadata_csv: Path | None = None,
) -> dict[str, Any]:
    """Return a validated spectrum and observation-metadata manifest.

    Metadata is a UTF-8 CSV with a required `relative_path` column. Values are
    relative to `dataset_root`, such as `train/olivine/spectrum_001.csv`.
    """

    root = dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise SpectralManifestError(f"Dataset directory does not exist: {root}")
    metadata = _metadata_index(metadata_csv)
    expected_labels = set(taxonomy.label_ids)
    seen_metadata: set[str] = set()
    records: list[dict[str, Any]] = []

    for split, split_directory in _dataset_splits(root).items():
        label_directories = sorted(path for path in split_directory.iterdir() if path.is_dir())
        if not label_directories:
            raise SpectralManifestError(f"No class directories found in {split_directory}.")
        unknown = sorted(path.name for path in label_directories if path.name not in expected_labels)
        if unknown:
            raise SpectralManifestError(
                f"{split} contains labels absent from taxonomy: {', '.join(unknown)}"
            )
        for label_directory in label_directories:
            spectra = _spectrum_paths(label_directory)
            if not spectra:
                raise SpectralManifestError(
                    f"No spectrum files found for label '{label_directory.name}' in {split}."
                )
            for spectrum_path in spectra:
                relative_path = spectrum_path.relative_to(root).as_posix()
                bands = _band_count(spectrum_path)
                checksum = _sha256(spectrum_path)
                records.append(
                    {
                        "record_id": hashlib.sha256(
                            f"{relative_path}:{checksum}".encode("utf-8")
                        ).hexdigest()[:16],
                        "relative_path": relative_path,
                        "split": split,
                        "label": label_directory.name,
                        "file": {
                            "sha256": checksum,
                            "bytes": spectrum_path.stat().st_size,
                            "format_suffix": spectrum_path.suffix.lower(),
                            "band_count": bands,
                        },
                        "metadata": metadata.get(relative_path, {}),
                    }
                )
                if relative_path in metadata:
                    seen_metadata.add(relative_path)
    unused_metadata = sorted(set(metadata) - seen_metadata)
    if unused_metadata:
        raise SpectralManifestError(
            "Metadata relative_path values do not match dataset spectra: "
            + ", ".join(unused_metadata)
        )
    if not records:
        raise SpectralManifestError("No spectrum files were found in the dataset.")
    return {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root),
        "taxonomy": {
            "version": taxonomy.version,
            "description": taxonomy.description,
            "classes": list(taxonomy.classes),
        },
        "record_count": len(records),
        "records": records,
    }


def write_spectral_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Write the manifest as readable JSON, creating its parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
