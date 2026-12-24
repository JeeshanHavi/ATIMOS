# ATIMOS

## Asteroid Terrain Imaging, Mapping, Observance and Surveillance

> **A modular, multi-model AI platform for asteroid surface analysis, terrain intelligence, spectral interpretation, observation monitoring, and synchronized scientific data fusion.**

---

# Project Description

**ATIMOS** — **Asteroid Terrain Imaging, Mapping, Observance and Surveillance** — is a specialized software platform being developed for the analysis, interpretation, mapping, and long-term observation of asteroid surfaces.

The system combines **computer vision, artificial intelligence, multispectral and hyperspectral analysis, spatial data processing, terrain reconstruction, and multi-model data fusion** into a unified computational architecture.

ATIMOS is designed around the idea that asteroid exploration data should not be processed as isolated datasets. Imaging data, terrain information, spectral observations, and temporal observations are instead processed through specialized AI models whose outputs are synchronized and integrated into a common scientific data structure.

The platform is intended to transform heterogeneous asteroid observations into structured, spatially aware, and scientifically traceable information.

![ATIMOS architecture diagram](docs/jeeshanhavi-atimos-diagram.png)

---

# Core Architecture

ATIMOS is based on a **multi-model intelligence architecture**.

Rather than relying on a single monolithic AI system, the platform uses multiple specialized analytical modules. Each module processes a specific category of asteroid data and produces structured outputs.

These outputs are then integrated by the **ADFS — Asteroid Data Fusion and Synchronization System**.

```text
                           ASTEROID OBSERVATION DATA
                                      │
                                      ▼
                        DATA INGESTION & PREPROCESSING
                                      │
                                      ▼
                 ┌────────────────────┼────────────────────┐
                 │                    │                    │
                 ▼                    ▼                    ▼
          TERRAIN / IMAGING       SPECTRAL AI        OBSERVATION AI
               AI MODEL              MODEL                MODEL
                 │                    │                    │
                 ▼                    ▼                    ▼
          Terrain Features      Mineralogical       Temporal Changes
          Surface Geometry      Classification      Anomaly Detection
          Hazard Detection      Spectral Analysis   Feature Tracking
                 │                    │                    │
                 └────────────────────┼────────────────────┘
                                      │
                                      ▼
               ADFS — ASTEROID DATA FUSION & SYNCHRONIZATION SYSTEM
                                      │
                                      ▼
                        UNIFIED ASTEROID DATA PACKAGE
                                      │
                    ┌─────────────────┼──────────────────┐
                    ▼                 ▼                  ▼
               VISUALIZATION       ANALYSIS          DATA EXPORT
```

---

# Primary System Objectives

ATIMOS is being developed to support:

- Asteroid surface terrain analysis
- High-resolution surface mapping
- 2D and 3D terrain representation
- Surface feature detection and classification
- Multispectral and hyperspectral data processing
- Mineralogical and compositional analysis
- Spatial anomaly detection
- Potential resource-region identification
- Terrain hazard assessment
- Multi-temporal surface observation
- Surface change detection
- Synchronization of multiple AI model outputs
- Generation of a unified asteroid data package
- Scientific visualization and downstream mission analysis

---

# Core Analytical Modules

## 1. Terrain and Surface Imaging Intelligence

The terrain imaging system is responsible for extracting structural, visual, and geometric information from asteroid surface observations.

Potential areas of analysis include:

- Craters
- Boulders
- Ridges
- Depressions
- Slopes
- Surface roughness
- Regolith distribution
- Fractures
- Lineaments
- Hazardous terrain
- Unusual surface formations
- Geometric anomalies

The module may process different forms of imaging and spatial data, including optical imagery, stereo imagery, depth information, point clouds, digital elevation data, and surface meshes.

Its output should contain structured spatial information rather than only annotated images.

Example output structure:

```text
Feature ID
Feature Type
Spatial Coordinates
Image or Map Reference
Bounding Region / Geometry
Physical Measurements
Detection Confidence
Observation Metadata
Processing Metadata
```

---

## 2. Spectral and Mineralogical Intelligence

The spectral analysis system is responsible for processing multispectral and hyperspectral asteroid observations.

Different materials on asteroid surfaces exhibit different spectral characteristics. This module is intended to extract spectral patterns and estimate the composition or material characteristics of surface regions.

Potential capabilities include:

- Spectral preprocessing
- Noise reduction
- Reflectance normalization
- Spectral feature extraction
- Spectral signature classification
- Mineral identification
- Material clustering
- Compositional anomaly detection
- Spectral similarity analysis
- Resource-relevance analysis
- Classification confidence estimation

The output should remain spatially associated with the asteroid surface so that spectral results can be correlated with terrain and observational information.

Example output structure:

```text
Region ID
Spatial Coordinates
Spectral Signature Features
Predicted Material / Mineral Class
Classification Confidence
Spectral Similarity Scores
Resource Relevance Indicators
Observation Metadata
Processing Metadata
```

---

## 3. Observation and Surface Change Intelligence

ATIMOS is designed to support repeated observations of asteroid surfaces.

The observation analysis module compares datasets acquired at different times and identifies meaningful changes while accounting for differences caused by imaging conditions, sensor characteristics, illumination, viewing angle, and resolution.

Potential analytical tasks include:

- Image-to-image comparison
- Temporal surface analysis
- Surface change detection
- Feature persistence tracking
- Temporal anomaly detection
- Observation consistency analysis
- Surface event identification
- Sensor comparison
- Change confidence estimation

Example output structure:

```text
Observation Pair / Sequence ID
Feature or Region ID
Previous State
Current State
Detected Change Type
Magnitude of Change
Spatial Coordinates
Temporal Metadata
Detection Confidence
Processing Metadata
```

---

# ADFS

## Asteroid Data Fusion and Synchronization System

The **ADFS** is the central integration layer of ATIMOS.

Its purpose is to synchronize and combine information generated by the different specialized AI models.

Without ADFS, terrain analysis, spectral analysis, and observation analysis would exist as disconnected datasets. ADFS establishes relationships between these outputs and integrates them into a common data representation.

The system is responsible for functions such as:

- Data normalization
- Schema standardization
- Coordinate alignment
- Spatial correlation
- Temporal synchronization
- Cross-model feature association
- Metadata preservation
- Confidence aggregation
- Duplicate handling
- Conflict handling
- Data provenance tracking
- Unified data package generation

### Example

A terrain model may detect a boulder field.

A spectral model may detect an unusual mineralogical signature within the same spatial region.

An observation model may identify a temporal anomaly affecting that region.

ADFS should associate these findings:

```text
Terrain Intelligence
        │
        ├── Boulder Field Detected
        │
Spectral Intelligence
        │
        ├── Mineralogical Anomaly Detected
        │
Observation Intelligence
        │
        ├── Temporal Change Detected
        │
        ▼
       ADFS
        │
        ▼
Unified Spatially-Associated Intelligence Record
```

The fusion process should preserve the original outputs and their sources instead of replacing them with a single opaque result.

---

# Unified Asteroid Data Package

The primary integrated output of ATIMOS is the **Unified Asteroid Data Package**.

This package acts as the common scientific data representation produced after synchronization and fusion.

It may contain:

```text
Unified Asteroid Data Package
│
├── Mission Metadata
├── Asteroid Metadata
├── Observation Records
│
├── Terrain Intelligence
│   ├── Features
│   ├── Geometry
│   ├── Hazards
│   └── Surface Measurements
│
├── Spectral Intelligence
│   ├── Spectral Features
│   ├── Material Classes
│   └── Mineralogical Estimates
│
├── Temporal Intelligence
│   ├── Observation History
│   ├── Detected Changes
│   └── Anomalies
│
├── Cross-Model Associations
│
├── Confidence and Quality Information
│
└── Processing Provenance
```

The exact storage format and serialization are defined by the **AUDP package** (`src/AUDP/package.py`, format version 1) — see below.

---

# Current Implementation Status

The architecture above is now implemented as working code. All modules live under `src/` and run offline on CPU (CUDA is used automatically when available).

| Module | Package | Status | What it does today |
|---|---|---|---|
| Terrain imaging AI | `src/ATICM/` | ✅ Working | Whole-image terrain classifier (PyTorch CNN, 5 classes), trained & evaluated |
| Spectral/mineral AI | `src/AMIMM/` | ✅ Implemented | 1-D CNN over reflectance spectra (6 mineral classes), trained & evaluated |
| Observation/change AI | `src/AGSOM/` | ✅ Implemented | Siamese before/after change detector (6 event classes), trained & evaluated |
| Data fusion | `src/ADFS/` | ✅ Working | Spatial association + confidence aggregation → AUDP JSON |
| Unified package | `src/AUDP/` | ✅ Working | AUDP schema, `load_audp`, `summarize_audp` (format_version 1) |
| Visualization | `src/visualization/` | ✅ Working | AUDP → self-contained HTML report + JSON summary |

> **Honest status:** all trained checkpoints are **synthetic-data smoke tests** (`models/*_synth/`). They validate the end-to-end pipeline — they are not scientific results on real asteroid data. See [Current Status & Scientific Boundaries](#current-status--scientific-boundaries) below.

## Repository Layout

```text
ATIMOS/
├── README.md                     ← this file
├── pyproject.toml                ← packaging (src-layout, torch/Pillow/numpy deps)
├── configs/                      ← taxonomy definitions (terrain / mineral / change events)
├── src/
│   ├── ATICM/                    ← terrain image classifier
│   ├── AMIMM/                    ← spectral mineral classifier
│   ├── AGSOM/                    ← temporal change detector
│   ├── ADFS/                     ← fusion layer + AUDP builder CLI
│   ├── AUDP/                     ← unified package schema
│   └── visualization/            ← AUDP → HTML report / summary
├── data/
│   ├── raw/terrain_img/          ← unlabelled asteroid images (18 files)
│   └── processed/                ← staging/, terrain_synth/, spectral_synth/, pairs_synth/
├── models/                       ← trained checkpoints (best.pt, metrics.json, evaluation.json)
├── docs/                         ← figures/, ATIMOS_Project_Documentation.docx
├── notebooks/
├── scripts/                      ← generate_synthetic.py, prepare_staging.py, gen_figures.py, build_docs.py
└── tests/                        ← 20 unittest smoke tests (all passing)
```

## Quick Start

```powershell
# environment (Windows)
$env:PYTHONPATH = "src"
pip install -e .          # or rely on PYTHONPATH for development

# generate synthetic training data (deterministic, seed=42)
python scripts/generate_synthetic.py

# train all three models
python -m ATICM.main train --data-dir data/processed/terrain_synth --output-dir models/aticm_synth --epochs 8
python -m AMIMM.main train --data-dir data/processed/spectral_synth --output-dir models/amimm_synth --epochs 10
python -m AGSOM.main train --data-dir data/processed/pairs_synth --output-dir models/agsom_synth --epochs 8

# predict with ADFS finding output
python -m ATICM.main predict --checkpoint models/aticm_synth/best.pt --image <img.png> --finding-output aticm_finding.json
python -m AMIMM.main predict --checkpoint models/amimm_synth/best.pt --spectrum <spectrum.csv> --finding-output amimm_finding.json
python -m AGSOM.main predict --checkpoint models/agsom_synth/best.pt --before <b.png> --after <a.png> --finding-output agsom_finding.json

# fuse findings into a Unified Asteroid Data Package
python -m ADFS.main build --finding aticm_finding.json --finding amimm_finding.json --finding agsom_finding.json --output audp.json

# visualize
python -m visualization.main report --audp audp.json --output report.html
python -m visualization.main summary --audp audp.json
```

## Module Details

### ATICM — Terrain Imaging Classification

- **Input:** RGB images in `train|val/<class>/` layout; classes from `configs/terrain_taxonomy.json` (boulder, crater, ridge, smooth_regolith, fracture).
- **Model:** 4-block CNN (conv3×3 → BatchNorm → ReLU → maxpool, widths 32→256), global average pool, dropout, linear head. Trained from scratch — no pretrained weights.
- **Augmentation:** horizontal/vertical flips only (no colour jitter — reflectance may be meaningful).
- **Outputs:** top-k class predictions; `--finding-output` emits ADFS Finding JSON.
- **Docs:** `src/ATICM/aticm.md`, `src/ATICM/README.md`.

### AMIMM — Mineral Identification & Mapping

- **Input:** single-spectrum reflectance CSVs (header + one data row, `band_count` columns) in class directories; classes from `configs/mineral_taxonomy.json` (olivine, pyroxene, plagioclase, hydrated_phyllosilicate, carbonate, metal_opx).
- **Model:** 1-D CNN (`Conv1d(k=7)` blocks, widths 32→256) over `(batch, 1, band_count)` spectra; per-spectrum min-max normalization.
- **Outputs:** top-k mineral classifications + confidence; `--finding-output` supported.
- **Docs:** `src/AMIMM/ammim.md`, `src/AMIMM/README.md`.

### AGSOM — Geo Surveillance & Observance

- **Input:** before/after image pairs in `train|val/<change_class>/<pair_id>/{before,after}.<ext>`; classes from `configs/change_events.json` (no_change, dust_migration, micro_impact, mass_movement, exposure_change, anomalous_change).
- **Model:** Siamese change detector — shared CNN encoder for both images, fusion head on `[before, after, after−before]` features.
- **Outputs:** change-class predictions; `--finding-output` supported.
- **Docs:** `src/AGSOM/agsom.md`, `src/AGSOM/README.md`.

### ADFS — Data Fusion & Synchronization

- Canonical `Finding` / `SpatialRegion` schemas (`src/ADFS/records.py`) with `findings_from_predictions` adapters.
- Fusion (`src/ADFS/fusion.py`): single-linkage spatial clustering (union-find), confidence aggregation, unlocated-findings preservation.
- `python -m ADFS.main build` writes the AUDP JSON with terrain/spectral/temporal intelligence sections, associations, confidence summary, and provenance.
- **Docs:** `src/ADFS/adfs.md`, `src/ADFS/README.md`.

### AUDP — Unified Asteroid Data Package

- `src/AUDP/package.py`: `UnifiedAsteroidDataPackage`, `AUDP_FORMAT_VERSION = 1`, `load_audp()` (version-validated), `summarize_audp()`.
- Self-describing JSON: `format`, `format_version`, `package_id`, `created_utc`, `metadata` (mission/asteroid), three intelligence sections, `associations`, `confidence_summary`, `provenance`.

### Visualization

- `src/visualization/report.py`: dependency-free HTML report — summary cards, per-module findings tables with confidence bars, association table, provenance.
- `python -m visualization.main report|summary --audp <file>`.

## Data Pipeline

```text
raw images ──► scripts/prepare_staging.py ──► data/processed/staging/ (PNG + index.csv + contact_sheet.png)
                                                        │
                                          human labelling (index.csv label column)
                                                        │
                                          sort into train/<class>/ & val/<class>/
                                                        │
scripts/generate_synthetic.py ──► data/processed/{terrain,spectral,pairs}_synth/ (labelled, deterministic)
                                                        │
                                    manifests (per-file SHA-256 provenance) ──► train ──► checkpoints
                                                        │
                                    predict --finding-output ──► ADFS build ──► AUDP ──► report.html
```

## Testing

```powershell
python -m unittest discover -s tests -v   # 20 tests, all passing
```

Coverage: dataset discovery, model forward passes, classification reports, manifest provenance, Finding validation, spatial association, AUDP round-trip, HTML report rendering.

## Current Status & Scientific Boundaries

**Works today (verified end-to-end on synthetic data):** all three models train/evaluate/predict; predict emits ADFS findings; ADFS fuses into AUDP; AUDP loads/summarizes; HTML reports render; manifests provide provenance.

**Limitations:**

- All checkpoints are synthetic smoke tests — ATICM/AMIMM reach ~100% val accuracy because synthetic classes are trivially separable; AGSOM ~83%.
- ATICM is whole-image classification only — no detection, segmentation, or spatial coordinates (findings land in ADFS's `unlocated` association).
- AMIMM's spectral format is provisional (single-row CSVs, min-max normalization); real ENVI/PDS products and wavelength calibration are future work.
- AGSOM lacks registration/photometric normalization — required before real change detection is meaningful.
- ADFS association is geometric only — no semantic rules, coordinate transforms, or conflict adjudication yet.
- No real labelled asteroid dataset exists in the repo yet.

## Roadmap

1. **Real data:** PDS OSIRIS-REx/Hayabusa2/Dawn imagery; OVIRS/NIRS3/VIR spectra; RELAB/USGS spectral libraries.
2. **ATICM v2:** detection/segmentation with spatial footprints.
3. **AMIMM v2:** authoritative spectral format, calibration, continuum removal, spectral unmixing.
4. **AGSOM v2:** registration + photometric normalization, per-pixel change maps, trajectory/rotation dynamics.
5. **ADFS v2:** semantic rules, coordinate-frame transforms, temporal alignment, conflict policies.
6. **Shared infra:** consolidate loaders/preprocessing into `src/ingestion` and `src/preprocessing`.

## Documentation

- **`docs/ATIMOS_Project_Documentation.docx`** — comprehensive project document (architecture, math, code walkthroughs, synthetic-data results, CLI reference, schemas, glossary). Regenerate: `python scripts/gen_figures.py && python scripts/build_docs.py`.
- Per-module docs: `src/<MODULE>/<module>.md` and `src/<MODULE>/README.md`.
- `pyproject.toml` for packaging; `tests/` for the test suite.

## License

Proprietary / research project — all rights reserved unless otherwise stated.
