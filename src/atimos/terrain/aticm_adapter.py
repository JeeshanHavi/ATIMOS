"""Convert ATICM ``predict`` output into an ATIMOS ``TerrainFeature``."""

from __future__ import annotations

import hashlib
from typing import Any

from ..core import ProcessingMetadata
from ..ingestion import Observation
from .schema import TerrainFeature

ATICM_MODEL_NAME = "ATICM"


def terrain_feature_from_aticm(
    prediction: dict[str, Any], observation: Observation, model_version: str
) -> TerrainFeature:
    """Use the top-ranked ATICM class as a whole-image terrain feature."""

    ranked = prediction.get("predictions") or []
    if not ranked:
        raise ValueError("ATICM prediction contains no ranked classes.")
    top = ranked[0]
    feature_id = hashlib.sha256(
        f"{observation.metadata.observation_id}:{top['class']}".encode("utf-8")
    ).hexdigest()[:16]
    return TerrainFeature(
        feature_id=feature_id,
        feature_type=top["class"],
        spatial=observation.spatial,
        confidence=float(top["confidence"]),
        observation=observation.metadata,
        processing=ProcessingMetadata(
            model_name=ATICM_MODEL_NAME,
            model_version=model_version,
            parameters={"checkpoint": prediction.get("checkpoint")},
        ),
        measurements={"ranked_predictions": ranked},
    )
