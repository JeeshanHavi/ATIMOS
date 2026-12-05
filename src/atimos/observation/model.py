"""Interface for models that compare repeated observations of the same surface."""

from __future__ import annotations

from typing import Iterable, Protocol

from ..ingestion import Observation
from .schema import SurfaceChange


class ObservationModel(Protocol):
    def analyse(self, observations: Iterable[Observation]) -> list[SurfaceChange]: ...
