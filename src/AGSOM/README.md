# AGSOM: Asteroid Geo Surveillance and Observance Model

## Purpose

AGSOM is the temporal-intelligence module of ATIMOS. It monitors asteroid
surfaces across repeated observation passes to detect dynamic changes —
dust migration, micro-impacts, mass movement, exposure changes — and to
track hazards relevant to mission planning and in-situ operations.

Where ATICM classifies terrain in single images and AMIMM classifies surface
composition from spectra, AGSOM consumes **observation pairs** (or sequences)
of the same surface region acquired at different times and predicts what
changed between them.

## Status

**Skeleton.** Implemented so far:

- `config.py` — `DataConfig`, `ModelConfig`, `TrainingConfig` dataclasses.
- `ai_models/change_detector.py` — `ChangeDetector`, a Siamese-style CNN
  that encodes `before`/`after` images and classifies the change event.
- `preprocessing/pairs.py` — deterministic pair transform (resize, tensor,
  normalization); registration/photometric normalization are TODOs.
- `loaders.py` — `ObservationPairDataset` structure; discovery is stubbed
  pending the authoritative pair format.
- `data_ingestion/observation_manifest.py` — change-event taxonomy loading;
  manifest generation is stubbed.
- `main.py` — CLI argument parsing; handlers raise `NotImplementedError`.
- `configs/change_events.json` — provisional 6-class change taxonomy.

Not implemented: pair-format discovery, image registration, photometric
normalization, per-pixel change maps, trajectory/rotation dynamics estimation,
the train/eval loop, and ADFS output records.

## Planned input data

- Co-registered before/after image pairs of the same surface region, with
  acquisition-time and instrument metadata.
- Long-term observation sequences for feature-persistence tracking.
- Spacecraft/asteroid state vectors for trajectory and rotation analysis.

## Dataset layout (provisional)

```text
data/processed/observations/
├── pairs/
│   └── <pair_id>/
│       ├── before.png
│       ├── after.png
│       └── label.txt
└── metadata.csv
```

## Commands (planned)

```powershell
$env:PYTHONPATH = "src"

python -m AGSOM.main manifest --data-dir data/processed/observations
python -m AGSOM.main train --data-dir data/processed/observations --epochs 20
python -m AGSOM.main predict --checkpoint models/agsom/best.pt --before a.png --after b.png
```

## Module files

| File | Responsibility |
| --- | --- |
| `config.py` | Validated data, architecture, and training configuration. |
| `ai_models/change_detector.py` | Siamese observation-pair change classifier. |
| `preprocessing/pairs.py` | Pair image transforms. |
| `loaders.py` | Observation-pair dataset and data loaders. |
| `data_ingestion/observation_manifest.py` | Change taxonomy and provenance manifest. |
| `training.py` | Training loop and checkpointing (stub). |
| `main.py` | Command-line workflows (skeleton). |
