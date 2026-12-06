"""Command-line entry point for ADFS: fuse model findings into an AUDP.

Each ``--finding`` argument points to a JSON file containing either a single
finding object or a list of finding objects as defined in
:mod:`ADFS.records`. Findings may also be produced by wrapping model
``predict`` outputs; see ``src/ADFS/README.md`` for the expected shape.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .fusion import AsteroidDataFusion, FusionError


def _load_findings(path: Path) -> list[dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FusionError(f"Finding file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise FusionError(f"Finding file is not valid JSON: {path}") from error
    if isinstance(payload, dict):
        payload = payload.get("findings", [payload])
    if not isinstance(payload, list):
        raise FusionError(f"Finding file must contain an object or a list: {path}")
    return payload


def _load_json_object(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FusionError(f"Metadata file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise FusionError(f"Metadata file is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise FusionError(f"Metadata file must contain a JSON object: {path}")
    return payload


def build(arguments: argparse.Namespace) -> None:
    fusion = AsteroidDataFusion()
    total = 0
    for finding_file in arguments.finding:
        findings = _load_findings(finding_file)
        fusion.ingest_many(findings)
        total += len(findings)
    if total == 0:
        raise FusionError("No findings were supplied; nothing to fuse.")

    package = fusion.build_package(
        mission_metadata=_load_json_object(arguments.mission_metadata),
        asteroid_metadata=_load_json_object(arguments.asteroid_metadata),
    )
    package.write(arguments.output)
    print(
        f"Fused {total} findings into {len(package.associations)} associations "
        f"and wrote AUDP to {arguments.output}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fuse ATIMOS model findings into a Unified Asteroid Data Package."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fuse = commands.add_parser("build", help="Fuse finding JSON files into an AUDP.")
    fuse.add_argument(
        "--finding",
        type=Path,
        action="append",
        required=True,
        help="JSON file with one finding or a list of findings (repeatable).",
    )
    fuse.add_argument("--output", type=Path, required=True)
    fuse.add_argument("--mission-metadata", type=Path)
    fuse.add_argument("--asteroid-metadata", type=Path)
    fuse.set_defaults(handler=build)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
