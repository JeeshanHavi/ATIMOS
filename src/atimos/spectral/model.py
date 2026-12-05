"""Interface for multispectral/hyperspectral material classification models."""

from __future__ import annotations

from typing import Iterable, Protocol

from ..ingestion import Observation
from .schema import SpectralRegion


class SpectralModel(Protocol):
    def analyse(self, observations: Iterable[Observation]) -> list[SpectralRegion]: ...
