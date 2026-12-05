"""JSON export. The long-term storage format is still to be decided (see README)."""

from __future__ import annotations

import json
from pathlib import Path

from ..package import UnifiedAsteroidDataPackage


def write_package_json(package: UnifiedAsteroidDataPackage, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(package.to_dict(), indent=2), encoding="utf-8")
