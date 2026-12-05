"""Interface every terrain model (classifier, detector, segmenter, DEM analyser) implements."""

from __future__ import annotations

from typing import Iterable, Protocol

from ..ingestion import Observation
from .schema import TerrainFeature


class TerrainModel(Protocol):
    def analyse(self, observations: Iterable[Observation]) -> list[TerrainFeature]: ...
