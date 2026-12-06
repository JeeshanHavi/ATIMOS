# ADFS: Asteroid Data Fusion and Synchronization System

## Purpose

ADFS is the central integration layer of ATIMOS. The three model modules —
ATICM (terrain), AMIMM (spectral), AGSOM (temporal) — produce independent
analytical outputs. ADFS normalizes those outputs into canonical
:class:`Finding` records, associates findings that refer to the same surface
region, and emits the **Unified Asteroid Data Package (AUDP)** — the single
integrated scientific product of the platform.

## Status

**Implemented (v0.1).**

- `records.py` — `Finding` and `SpatialRegion` canonical schemas with
  validation and serialization.
- `fusion.py` — `AsteroidDataFusion`: ingest, validate, spatially associate
  (single-linkage clustering over region overlap / shared `region_id`),
  aggregate confidence, preserve provenance.
- `audp.py` — `UnifiedAsteroidDataPackage`: the AUDP JSON structure with
  terrain/spectral/temporal intelligence sections, cross-model associations,
  confidence/quality summary, and processing provenance.
- `main.py` — `build` command: fuse finding JSON files into an AUDP.

## Finding format

Each finding is a JSON object:

```json
{
  "finding_id": "aticm-001",
  "module": "aticm",
  "kind": "terrain_classification",
  "label": "boulder",
  "confidence": 0.87,
  "spatial": {
    "center": [0.12, -0.55, 0.82],
    "radius_m": 4.0,
    "region_id": "nightingale",
    "frame": "body_fixed"
  },
  "observed_at": "2026-01-01T00:00:00Z",
  "source_ref": "models/aticm/best.pt",
  "raw_output": {},
  "processing": {}
}
```

`module` must be one of `aticm`, `amimm`, `agsom`. `spatial` may be `null`;
such findings are preserved under an `unlocated` association.

## Commands

```powershell
$env:PYTHONPATH = "src"

python -m ADFS.main build `
  --finding findings_aticm.json `
  --finding findings_amimm.json `
  --finding findings_agsom.json `
  --mission-metadata mission.json `
  --asteroid-metadata bennu.json `
  --output audp.json
```

## Current boundary

- Association is geometric only (region overlap / shared id). Semantic
  correlation rules (e.g. "boulder field + olivine signature + fresh ejecta")
  are future work.
- Model `predict` commands do not yet emit `Finding` JSON; adapters that map
  predict outputs to findings (with spatial metadata) are the next step.
- Coordinate frames are recorded but not transformed; ADFS assumes all
  spatial data arrives in a consistent `body_fixed` frame.
