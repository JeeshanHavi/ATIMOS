"""Metadata carried by every model output so ADFS can align and trace it."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class SpatialReference:
    """Where on the asteroid a record applies.

    ``region_id`` is the shared surface-region key ADFS uses for association
    until full coordinate alignment exists. Coordinates are body-fixed
    latitude/longitude in degrees when known.
    """

    region_id: str
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    image_reference: str | None = None
    geometry: dict[str, Any] | None = None


@dataclass(frozen=True)
class ObservationMetadata:
    """Which observation (instrument, time, mission) a record was derived from."""

    observation_id: str
    instrument: str | None = None
    acquired_at: datetime | None = None
    mission_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProcessingMetadata:
    """Which model and version produced a record, for provenance tracking."""

    model_name: str
    model_version: str
    processed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    parameters: dict[str, Any] = field(default_factory=dict)
