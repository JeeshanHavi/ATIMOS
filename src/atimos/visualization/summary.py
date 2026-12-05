"""Human-readable overview of a data package."""

from __future__ import annotations

from ..package import UnifiedAsteroidDataPackage


def summarize(package: UnifiedAsteroidDataPackage) -> str:
    name = package.asteroid.get("name", "unknown asteroid")
    return "\n".join(
        [
            f"ATIMOS data package for {name} (format {package.format_version})",
            f"  observations:  {len(package.observations)}",
            f"  terrain:       {len(package.terrain)}",
            f"  spectral:      {len(package.spectral)}",
            f"  temporal:      {len(package.temporal)}",
            f"  associations:  {len(package.associations)}",
        ]
    )
