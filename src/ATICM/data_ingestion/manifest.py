"""Build a traceable manifest for an ATICM labelled-image dataset."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from ..loaders import SUPPORTED_IMAGE_SUFFIXES


class ManifestValidationError(ValueError):
    """Raised when images, labels, taxonomy, or metadata cannot be reconciled."""


@dataclass(frozen=True)
class TerrainTaxonomy:
    """The reviewed set of terrain labels accepted by an ATICM dataset."""

    version: str
    description: str
    classes: tuple[dict[str, str], ...]

    @property
    def label_ids(self) -> tuple[str, ...]:
        return tuple(item["id"] for item in self.classes)


def load_taxonomy(path: Path) -> TerrainTaxonomy:
    """Load and validate the editable ATICM terrain-taxonomy JSON file."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ManifestValidationError(f"Taxonomy file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ManifestValidationError(f"Taxonomy file is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ManifestValidationError("Taxonomy must be a JSON object.")
    version = payload.get("version")
    description = payload.get("description", "")
    classes = payload.get("classes")
    if not isinstance(version, str) or not version.strip():
        raise ManifestValidationError("Taxonomy requires a non-empty string 'version'.")
    if not isinstance(description, str):
        raise ManifestValidationError("Taxonomy 'description' must be a string.")
    if not isinstance(classes, list) or len(classes) < 2:
        raise ManifestValidationError("Taxonomy requires at least two class definitions.")

    normalized: list[dict[str, str]] = []
    label_ids: set[str] = set()
    for item in classes:
        if not isinstance(item, dict):
            raise ManifestValidationError("Each taxonomy class must be a JSON object.")
        identifier = item.get("id")
        display_name = item.get("display_name")
        item_description = item.get("description", "")
        if not isinstance(identifier, str) or not identifier:
            raise ManifestValidationError("Every taxonomy class requires a non-empty string 'id'.")
        if not isinstance(display_name, str) or not display_name:
            raise ManifestValidationError(
                "Every taxonomy class requires a non-empty string 'display_name'."
            )
        if not isinstance(item_description, str):
            raise ManifestValidationError(f"Taxonomy description for '{identifier}' must be a string.")
        if identifier in label_ids:
            raise ManifestValidationError(f"Taxonomy label is duplicated: {identifier}")
        if not all(character.islower() or character.isdigit() or character == "_" for character in identifier):
            raise ManifestValidationError(
                f"Taxonomy label '{identifier}' must use lowercase letters, digits, and underscores."
            )
        label_ids.add(identifier)
        normalized.append(
            {"id": identifier, "display_name": display_name, "description": item_description}
        )
    return TerrainTaxonomy(version, description, tuple(normalized))


def _image_paths(directory: Path) -> list[Path]:
    return sorted(
        candidate
        for candidate in directory.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata_index(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    try:
        stream = path.open("r", encoding="utf-8-sig", newline="")
    except FileNotFoundError as error:
        raise ManifestValidationError(f"Metadata CSV does not exist: {path}") from error
    with stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "relative_path" not in reader.fieldnames:
            raise ManifestValidationError("Metadata CSV must have a 'relative_path' column.")
        records: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            relative_path = (row.get("relative_path") or "").replace("\\", "/").strip()
            if not relative_path:
                raise ManifestValidationError(
                    f"Metadata CSV row {line_number} has an empty relative_path."
                )
            if relative_path in records:
                raise ManifestValidationError(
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


def _image_dimensions(path: Path) -> tuple[int, int, str, int]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            channels = len(image.getbands())
            image.verify()
    except (OSError, ValueError) as error:
        raise ManifestValidationError(f"Unable to decode image: {path}") from error
    return width, height, mode, channels


def build_manifest(
    dataset_root: Path, taxonomy: TerrainTaxonomy, metadata_csv: Path | None = None
) -> dict[str, Any]:
    """Return a validated image and observation-metadata manifest.

    Metadata is a UTF-8 CSV with a required `relative_path` column. Values are
    relative to `dataset_root`, such as `train/crater/observation_01.tif`.
    Every additional populated column is retained with the matching record.
    """

    root = dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise ManifestValidationError(f"Dataset directory does not exist: {root}")
    metadata = _metadata_index(metadata_csv)
    expected_labels = set(taxonomy.label_ids)
    seen_metadata: set[str] = set()
    records: list[dict[str, Any]] = []

    for split, split_directory in _dataset_splits(root).items():
        label_directories = sorted(path for path in split_directory.iterdir() if path.is_dir())
        if not label_directories:
            raise ManifestValidationError(f"No class directories found in {split_directory}.")
        unknown = sorted(path.name for path in label_directories if path.name not in expected_labels)
        if unknown:
            raise ManifestValidationError(
                f"{split} contains labels absent from taxonomy: {', '.join(unknown)}"
            )
        for label_directory in label_directories:
            images = _image_paths(label_directory)
            if not images:
                raise ManifestValidationError(
                    f"No supported images found for label '{label_directory.name}' in {split}."
                )
            for image_path in images:
                relative_path = image_path.relative_to(root).as_posix()
                width, height, mode, channels = _image_dimensions(image_path)
                checksum = _sha256(image_path)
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
                            "bytes": image_path.stat().st_size,
                            "format_suffix": image_path.suffix.lower(),
                            "source_mode": mode,
                            "source_channels": channels,
                            "width_px": width,
                            "height_px": height,
                        },
                        "metadata": metadata.get(relative_path, {}),
                    }
                )
                if relative_path in metadata:
                    seen_metadata.add(relative_path)
    unused_metadata = sorted(set(metadata) - seen_metadata)
    if unused_metadata:
        raise ManifestValidationError(
            "Metadata relative_path values do not match dataset images: " + ", ".join(unused_metadata)
        )
    if not records:
        raise ManifestValidationError("No supported image files were found in the dataset.")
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


def write_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Write the manifest as readable JSON, creating its parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
