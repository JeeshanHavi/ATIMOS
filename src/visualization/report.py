"""Render an AUDP payload as a self-contained HTML report.

No external dependencies: the report is a single HTML file with inline CSS,
suitable for opening in any browser or archiving alongside the AUDP JSON.
"""

from __future__ import annotations

import html
from typing import Any

from AUDP import load_audp, summarize_audp

_MODULE_TITLES = {
    "aticm": "Terrain Intelligence (ATICM)",
    "amimm": "Spectral Intelligence (AMIMM)",
    "agsom": "Temporal Intelligence (AGSOM)",
}

_CSS = """
body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 2rem; color: #1c2430; background: #f6f7f9; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.1rem; margin-top: 2rem; border-bottom: 2px solid #d5dbe3; padding-bottom: .3rem; }
.cards { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }
.card { background: #fff; border: 1px solid #d5dbe3; border-radius: 8px; padding: .8rem 1.2rem; min-width: 9rem; }
.card .value { font-size: 1.4rem; font-weight: 600; }
.card .label { font-size: .8rem; color: #5a6472; text-transform: uppercase; letter-spacing: .04em; }
table { border-collapse: collapse; width: 100%; background: #fff; font-size: .85rem; }
th, td { border: 1px solid #e2e6ec; padding: .4rem .6rem; text-align: left; }
th { background: #eef1f5; }
.confbar { background: #e2e6ec; border-radius: 4px; height: 10px; width: 90px; display: inline-block; vertical-align: middle; }
.confbar > span { display: block; height: 10px; border-radius: 4px; background: #3a6fd8; }
.tag { display: inline-block; padding: .1rem .45rem; border-radius: 10px; font-size: .75rem; background: #e8eefb; color: #2c4a8a; }
.muted { color: #7a8494; font-size: .85rem; }
pre { background: #fff; border: 1px solid #e2e6ec; border-radius: 8px; padding: 1rem; overflow-x: auto; font-size: .8rem; }
"""


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _confidence_bar(confidence: float) -> str:
    pct = max(0.0, min(1.0, confidence)) * 100
    return (
        f'<span class="confbar"><span style="width:{pct:.0f}%"></span></span> '
        f"{pct:.0f}%"
    )


def _metadata_table(title: str, data: dict[str, Any]) -> str:
    if not data:
        return ""
    rows = "".join(
        f"<tr><th>{_esc(key)}</th><td>{_esc(value)}</td></tr>" for key, value in data.items()
    )
    return f"<h3>{_esc(title)}</h3><table>{rows}</table>"


def _finding_table(module: str, section: dict[str, Any]) -> str:
    records = section.get("records", [])
    if not records:
        return ""
    rows = []
    for record in records:
        processing = record.get("processing", {})
        rank = processing.get("rank", "—")
        rows.append(
            "<tr>"
            f"<td><code>{_esc(record.get('finding_id'))}</code></td>"
            f"<td>{_esc(record.get('kind'))}</td>"
            f"<td><span class='tag'>{_esc(record.get('label'))}</span></td>"
            f"<td>{_confidence_bar(float(record.get('confidence', 0.0)))}</td>"
            f"<td>{_esc(rank)}</td>"
            f"<td class='muted'>{_esc(record.get('source_ref') or '—')}</td>"
            "</tr>"
        )
    body = "".join(rows)
    return (
        f"<h2>{_esc(_MODULE_TITLES.get(module, module))}</h2>"
        f"<p class='muted'>{len(records)} record(s)</p>"
        "<table><tr><th>Finding</th><th>Kind</th><th>Label</th>"
        "<th>Confidence</th><th>Rank</th><th>Source</th></tr>"
        f"{body}</table>"
    )


def _associations_table(associations: list[dict[str, Any]]) -> str:
    if not associations:
        return ""
    rows = []
    for assoc in associations:
        agreement = "yes" if assoc.get("label_agreement") else "no"
        rows.append(
            "<tr>"
            f"<td><code>{_esc(assoc.get('association_id'))}</code></td>"
            f"<td>{_esc(', '.join(assoc.get('modules', [])))}</td>"
            f"<td>{_esc(', '.join(assoc.get('labels', [])))}</td>"
            f"<td>{_esc(agreement)}</td>"
            f"<td>{_confidence_bar(float(assoc.get('aggregated_confidence', 0.0)))}</td>"
            f"<td class='muted'>{_esc(len(assoc.get('member_finding_ids', [])))} members</td>"
            "</tr>"
        )
    body = "".join(rows)
    return (
        "<h2>Cross-Model Associations</h2>"
        "<table><tr><th>Association</th><th>Modules</th><th>Labels</th>"
        "<th>Label agreement</th><th>Aggregated confidence</th><th>Members</th></tr>"
        f"{body}</table>"
    )


def render_html_report(audp_path: str) -> str:
    """Load an AUDP JSON file and return a complete HTML report string."""

    payload = load_audp(audp_path)
    summary = summarize_audp(payload)

    cards = (
        f"<div class='card'><div class='value'>{summary['finding_count']}</div>"
        "<div class='label'>Findings</div></div>"
        f"<div class='card'><div class='value'>{summary['association_count']}</div>"
        "<div class='label'>Associations</div></div>"
        f"<div class='card'><div class='value'>"
        f"{summary['mean_finding_confidence'] * 100:.0f}%</div>"
        "<div class='label'>Mean confidence</div></div>"
        f"<div class='card'><div class='value'>"
        f"{summary['terrain_records'] + summary['spectral_records'] + summary['temporal_records']}</div>"
        "<div class='label'>Module records</div></div>"
    )

    sections = [
        _finding_table("aticm", payload.get("terrain_intelligence", {})),
        _finding_table("amimm", payload.get("spectral_intelligence", {})),
        _finding_table("agsom", payload.get("temporal_intelligence", {})),
        _associations_table(payload.get("cross_model_associations", [])),
        "<h2>Mission Metadata</h2>"
        + _metadata_table("Mission", payload.get("mission_metadata", {})),
        "<h2>Asteroid Metadata</h2>"
        + _metadata_table("Asteroid", payload.get("asteroid_metadata", {})),
        "<h2>Provenance</h2><pre>"
        + _esc(payload.get("processing_provenance", {}))
        + "</pre>",
    ]

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>ATIMOS AUDP Report</title>"
        f"<style>{_CSS}</style></head><body>"
        "<h1>Unified Asteroid Data Package</h1>"
        f"<p class='muted'>Created { _esc(summary['created_at']) } · "
        f"format v{_esc(summary['format_version'])} · "
        f"modules: {_esc(', '.join(summary['modules']) or 'none')}</p>"
        f"<div class='cards'>{cards}</div>"
        + "".join(section for section in sections if section)
        + "</body></html>"
    )


def write_html_report(audp_path: str, output_path: str) -> None:
    """Render an AUDP JSON file to a standalone HTML report file."""

    from pathlib import Path

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(render_html_report(audp_path), encoding="utf-8")
