"""Unified Asteroid Data Package, following the README package tree."""

from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core import ObservationMetadata
from ..observation import SurfaceChange
from ..spectral import SpectralRegion
from ..terrain import TerrainFeature

PACKAGE_FORMAT_VERSION = "0.1.0"


@dataclass(frozen=True)
class CrossModelAssociation:
    """Links outputs from different models that describe the same surface region."""

    region_id: str
    terrain_feature_ids: tuple[str, ...] = ()
    spectral_region_ids: tuple[str, ...] = ()
    change_ids: tuple[str, ...] = ()
    combined_confidence: float | None = None


@dataclass(frozen=True)
class UnifiedAsteroidDataPackage:
    mission: dict[str, Any]
    asteroid: dict[str, Any]
    observations: tuple[ObservationMetadata, ...] = ()
    terrain: tuple[TerrainFeature, ...] = ()
    spectral: tuple[SpectralRegion, ...] = ()
    temporal: tuple[SurfaceChange, ...] = ()
    associations: tuple[CrossModelAssociation, ...] = ()
    provenance: tuple[dict[str, Any], ...] = ()
    format_version: str = field(default=PACKAGE_FORMAT_VERSION)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(dataclasses.asdict(self))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, enum.Enum):
        return value.value
    return value
