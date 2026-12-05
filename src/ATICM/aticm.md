# ATICM: first model baseline

ATICM is initially implemented as an **Asteroid Terrain Imaging Classification
Model**. It is a supervised RGB image classifier intended as the terrain/imaging
model in the broader ATIMOS architecture. It is deliberately a compact,
offline-capable convolutional baseline: no pretrained weights or network access
are required.

## Labelled dataset layout

Use class names that reflect the taxonomy approved for the mission or dataset;
ATICM reads them from the directory names.

```text
data/processed/terrain/
├── train/
│   ├── boulder/
│   │   └── image_001.png
│   └── crater/
│       └── image_002.png
└── val/
    ├── boulder/
    └── crater/
```

`val/` is optional. If it is absent, ATICM makes a reproducible per-class split
from the labelled images. Each class then needs at least two images.

## Commands

From the repository root (after installing the project or setting `PYTHONPATH`
to `src`):

```powershell
python -m ATICM.main train --data-dir data/processed/terrain --epochs 20
python -m ATICM.main predict --checkpoint models/aticm/best.pt --image sample.png
```

Training writes `best.pt` and `metrics.json` to `models/aticm/`. The checkpoint
contains its class ordering, preprocessing size, architecture settings, and
validation metrics, so an inference result remains traceable to its model.

## Current boundary

This first version classifies whole images. Object detection, terrain geometry,
spectral classification, change detection, and ADFS fusion are later ATIMOS
modules; their interfaces should consume spatially referenced ATICM outputs.
