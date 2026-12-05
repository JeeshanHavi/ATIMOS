"""Raw asteroid observations as delivered to the analytical models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Protocol

from ..core import ObservationMetadata, SpatialReference


class ObservationKind(str, Enum):
    OPTICAL_IMAGE = "optical_image"
    STEREO_IMAGE = "stereo_image"
    ELEVATION_MODEL = "elevation_model"
    POINT_CLOUD = "point_cloud"
    MULTISPECTRAL = "multispectral"
    HYPERSPECTRAL = "hyperspectral"


@dataclass(frozen=True)
class Observation:
    """One ingested data product and the surface region it covers."""

    kind: ObservationKind
    path: Path
    metadata: ObservationMetadata
    spatial: SpatialReference


class ObservationSource(Protocol):
    """Anything that yields observations: a mission archive, a local folder, a stream."""

    def observations(self) -> Iterable[Observation]: ...
