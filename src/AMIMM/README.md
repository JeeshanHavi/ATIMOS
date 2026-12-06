# AMIMM: Asteroid Mineral Identification and Mapping Model

## Purpose

AMIMM is the spectral/mineralogical intelligence module of ATIMOS. Where
ATICM classifies whole terrain images, AMIMM classifies **reflectance
spectra** — either single-point spectra or per-pixel/per-region spectra —
into mineralogical classes defined by a reviewed taxonomy.

Its outputs are designed to be spatially referenced so that ADFS can later
correlate mineral maps with ATICM terrain features and temporal observations.

## Status

**Skeleton.** Implemented so far:

- `config.py` — `DataConfig`, `ModelConfig`, `TrainingConfig` dataclasses.
- `ai_models/mineral_classifier.py` — `MineralClassifier`, a compact 1D CNN
  over `(batch, 1, band_count)` spectra.
- `preprocessing/spectra.py` — per-spectrum normalization transform.
- `loaders.py` — dataset discovery for labelled per-spectrum CSVs.
- `data_ingestion/spectral_manifest.py` — mineral taxonomy loading;
  manifest generation is stubbed pending a fixed spectral format.
- `main.py` — CLI argument parsing (`manifest`, `train`, `evaluate`,
  `predict`); handlers raise `NotImplementedError`.
- `configs/mineral_taxonomy.json` — provisional 6-class mineral taxonomy.

Not implemented: spectral file format beyond single-spectrum CSVs, wavelength
axis handling, calibration, continuum removal, the train/eval loop, checkpoint
format, and ADFS output records.

## Planned input data

Spectra should arrive with wavelength calibration metadata. Candidate sources:

- Per-pixel spectra extracted from hyperspectral cubes (ENVI, PDS).
- Region-averaged spectra co-registered to ATICM terrain features.
- Laboratory spectra of analogue materials for classifier pre-training.

## Dataset layout (provisional)

```text
data/processed/spectral/
├── train/
│   ├── olivine/
│   │   └── spectrum_001.csv
│   └── pyroxene/
│       └── spectrum_002.csv
└── val/
    ├── olivine/
    └── pyroxene/
```

Each CSV holds a header row of band names and one row of reflectance values.
This format is provisional — see `TODO(amimm-format)` notes in `loaders.py`.

## Commands (planned)

```powershell
$env:PYTHONPATH = "src"

python -m AMIMM.main manifest --data-dir data/processed/spectral
python -m AMIMM.main train --data-dir data/processed/spectral --epochs 20
python -m AMIMM.main predict --checkpoint models/amimm/best.pt --spectrum spectrum.csv
```

## Module files

| File | Responsibility |
| --- | --- |
| `config.py` | Validated data, architecture, and training configuration. |
| `ai_models/mineral_classifier.py` | 1D CNN spectral classifier. |
| `preprocessing/spectra.py` | Spectrum normalization transforms. |
| `loaders.py` | Spectral dataset discovery and PyTorch data loaders. |
| `data_ingestion/spectral_manifest.py` | Mineral taxonomy and provenance manifest. |
| `training.py` | Training loop and checkpointing (stub). |
| `main.py` | Command-line workflows (skeleton). |
