"""Terrain and surface imaging intelligence (README module 1).

ATICM (``src/ATICM``) is the first implementation: a whole-image classifier.
``terrain_feature_from_aticm`` adapts its prediction JSON to ``TerrainFeature``.
"""

from .aticm_adapter import terrain_feature_from_aticm
from .model import TerrainModel
from .schema import TerrainFeature

__all__ = ["TerrainFeature", "TerrainModel", "terrain_feature_from_aticm"]
