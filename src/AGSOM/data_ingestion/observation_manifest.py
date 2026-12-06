"""Observation-pair provenance and metadata ingestion for AGSOM.

Records cover labelled before/after image pairs organized as::

    <split>/<change_class>/<pair_id>/{before,after}.<ext>

TODO(agsom-ingestion):
- Add acquisition timestamps, instruments, and registration/photometric
  metadata once real PDS/SPICE observation products are ingested.
- Link each pair record to its surface footprint so ADFS can fuse results
  with ATICM terrain and AMIMM spectral records.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..loaders import SUPPORTED_IMAGE_SUFFIXES


class AGSOMManifestError(ValueError):
    """Raised when an observation dataset or change taxonomy cannot be reconciled."""


@dataclass(frozen=True)
class ChangeEventTaxonomy:
    """The reviewed set of surface-change labels accepted by AGSOM."""

    version: str
    description: str
    classes: tuple[dict[str, str], ...]

    @property
    def label_ids(self) -> tuple[str, ...]:
        return tuple(item["id"] for item in self.classes)


def load_change_taxonomy(path: Path) -> ChangeEventTaxonomy:
    """Load and validate ``configs/change_events.json``."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise AGSOMManifestError(f"Taxonomy file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise AGSOMManifestError(f"Taxonomy file is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise AGSOMManifestError("Taxonomy must be a JSON object.")

    version = payload.get("version")
    description = payload.get("description", "")
    classes = payload.get("classes")
    if not isinstance(version, str) or not version.strip():
        raise AGSOMManifestError("Taxonomy requires a non-empty string 'version'.")
    if not isinstance(description, str):
        raise AGSOMManifestError("Taxonomy 'description' must be a string.")
    if not isinstance(classes, list) or len(classes) < 2:
        raise AGSOMManifestError("Taxonomy requires at least two class definitions.")

    normalized: list[dict[str, str]] = []
    label_ids: set[str] = set()
    for item in classes:
        if not isinstance(item, dict):
            raise AGSOMManifestError("Each taxonomy class must be a JSON object.")
        identifier = item.get("id")
        display_name = item.get("display_name")
        item_description = item.get("description", "")
        if not isinstance(identifier, str) or not identifier:
            raise AGSOMManifestError("Every class requires a non-empty string 'id'.")
        if not isinstance(display_name, str) or not display_name:
            raise AGSOMManifestError(
                "Every class requires a non-empty string 'display_name'."
            )
        if not isinstance(item_description, str):
            raise AGSOMManifestError(
                f"Taxonomy description for '{identifier}' must be a string."
            )
        if identifier in label_ids:
            raise AGSOMManifestError(f"Taxonomy label is duplicated: {identifier}")
        if not all(c.islower() or c.isdigit() or c == "_" for c in identifier):
            raise AGSOMManifestError(
                f"Taxonomy label '{identifier}' must use lowercase letters, digits, and underscores."
            )
        label_ids.add(identifier)
        normalized.append(
            {"id": identifier, "display_name": display_name, "description": item_description}
        )
    return ChangeEventTaxonomy(version, description, tuple(normalized))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _role_image(pair_directory: Path, role: str) -> Path | None:
    matches = sorted(
        path
        for path in pair_directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        and path.stem.lower() == role
    )
    if len(matches) > 1:
        raise AGSOMManifestError(
            f"Pair directory {pair_directory} contains multiple '{role}' images."
        )
    return matches[0] if matches else None


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "format_suffix": path.suffix.lower(),
    }


def _dataset_splits(root: Path) -> dict[str, Path]:
    if (root / "train").is_dir():
        splits = {"train": root / "train"}
        if (root / "val").is_dir():
            splits["val"] = root / "val"
        return splits
    return {"train": root}


def build_observation_manifest(
    dataset_root: Path, taxonomy: ChangeEventTaxonomy
) -> dict[str, Any]:
    """Return a validated manifest for labelled observation pairs."""

    root = dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise AGSOMManifestError(f"Dataset directory does not exist: {root}")
    expected_labels = set(taxonomy.label_ids)
    records: list[dict[str, Any]] = []

    for split, split_directory in _dataset_splits(root).items():
        label_directories = sorted(path for path in split_directory.iterdir() if path.is_dir())
        if not label_directories:
            raise AGSOMManifestError(f"No class directories found in {split_directory}.")
        unknown = sorted(
            path.name for path in label_directories if path.name not in expected_labels
        )
        if unknown:
            raise AGSOMManifestError(
                f"{split} contains labels absent from taxonomy: {', '.join(unknown)}"
            )
        for label_directory in label_directories:
            pair_directories = sorted(
                path for path in label_directory.iterdir() if path.is_dir()
            )
            if not pair_directories:
                raise AGSOMManifestError(
                    f"No observation pairs found for label '{label_directory.name}' in {split}."
                )
            for pair_directory in pair_directories:
                before_path = _role_image(pair_directory, "before")
                after_path = _role_image(pair_directory, "after")
                if before_path is None or after_path is None:
                    raise AGSOMManifestError(
                        f"Pair directory {pair_directory} must contain exactly one "
                        "'before' and one 'after' image."
                    )
                record_id = hashlib.sha256(
                    f"{pair_directory.relative_to(root).as_posix()}:"
                    f"{_sha256(before_path)}:{_sha256(after_path)}".encode("utf-8")
                ).hexdigest()[:16]
                records.append(
                    {
                        "record_id": record_id,
                        "pair_id": pair_directory.name,
                        "split": split,
                        "label": label_directory.name,
                        "before": _file_record(before_path, root),
                        "after": _file_record(after_path, root),
                        "observation": {
                            "acquired_at": None,
                            "instrument": None,
                            "registration": None,
                        },
                    }
                )
    if not records:
        raise AGSOMManifestError("No observation pairs were found in the dataset.")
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


def write_observation_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Write the manifest as readable JSON, creating its parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
