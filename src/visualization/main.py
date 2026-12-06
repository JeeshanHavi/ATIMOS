"""Command-line entry point for AUDP visualization and export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from AUDP import load_audp, summarize_audp

from .report import write_html_report


def report(arguments: argparse.Namespace) -> None:
    write_html_report(str(arguments.audp), str(arguments.output))
    print(f"Wrote HTML report to {arguments.output}")


def summary(arguments: argparse.Namespace) -> None:
    payload = load_audp(arguments.audp)
    print(json.dumps(summarize_audp(payload), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize and export Unified Asteroid Data Packages."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    report_cmd = commands.add_parser("report", help="Render an AUDP as HTML.")
    report_cmd.add_argument("--audp", type=Path, required=True)
    report_cmd.add_argument("--output", type=Path, required=True)
    report_cmd.set_defaults(handler=report)

    summary_cmd = commands.add_parser("summary", help="Print an AUDP summary.")
    summary_cmd.add_argument("--audp", type=Path, required=True)
    summary_cmd.set_defaults(handler=summary)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
