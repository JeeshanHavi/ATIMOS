# ATICM: Asteroid Terrain Imaging Classification Model

## Purpose

ATICM is the first runnable model in ATIMOS. It is a supervised PyTorch model
that classifies a complete asteroid-terrain image into one of the terrain
classes represented in a labelled training dataset.

The model does not hard-code scientific labels. It reads class names from the
dataset directory structure, so a mission team can use an approved taxonomy
such as `boulder`, `crater`, `ridge`, or another set of surface categories.
The trained checkpoint preserves the class order, which makes later
predictions traceable to their original labels.

ATICM is currently a whole-image classification baseline. It does not yet
detect the position of individual objects, segment terrain regions, reconstruct
3D geometry, analyse spectra, compare observations over time, or perform ADFS
data fusion.

## Input Data

ATICM accepts labelled two-dimensional raster images in these formats:

- PNG (`.png`)
- JPEG (`.jpg`, `.jpeg`)
- TIFF (`.tif`, `.tiff`)
- BMP (`.bmp`)
- WebP (`.webp`)

Every source image is converted to RGB before it reaches the model. This keeps
the neural-network input consistent even when a source is grayscale or
contains an alpha channel. 16-bit and floating-point grayscale rasters are
rescaled to 8 bits first (see `preprocessing/images.py`) instead of being
clipped at 255.

Use the following directory layout:

```text
data/processed/terrain/
├── train/
│   ├── boulder/
│   │   └── image_001.png
│   ├── crater/
│   │   └── image_002.tif
│   └── ridge/
│       └── image_003.jpg
└── val/
    ├── boulder/
    ├── crater/
    └── ridge/
```

Each first-level directory in `train/` and `val/` is one class label. Class
names must match between the two directories, and every class must contain an
image. The `val/` directory is optional; without it, ATICM creates a
deterministic validation split per class. In that case, every class needs at
least two images.

## Processing Pipeline

```text
Labelled terrain images
        |
        v
Dataset discovery and validation
        |
        v
RGB conversion, resizing, normalization, training augmentation
        |
        v
ATICM convolutional neural network
        |
        v
Class scores and confidence probabilities
        |
        v
Metrics, checkpoint, or prediction JSON
```

## Dataset Loading

`loaders.py` searches the class directories recursively for supported image
files. It checks that the dataset exists, has at least two classes, has a
usable validation arrangement, and has images in every class. The class names
are sorted into a stable order and mapped to numeric labels for PyTorch.

The module creates a shuffled training data loader and a deterministic
validation data loader. The order of the class labels is included in every
saved model checkpoint.

## Image Preprocessing

`preprocessing/features.py` defines the transforms shared by training and
inference.

Training images are:

1. Resized to a configurable square size (224 x 224 pixels by default).
2. Randomly flipped horizontally and vertically.
3. Converted to PyTorch tensors.
4. Normalized with standard ImageNet RGB mean and standard-deviation values.

Flips make the classifier more robust to terrain images captured at different
orientations. ATICM deliberately avoids colour jitter because brightness and
reflectance can be scientifically meaningful in planetary imagery. Validation
and prediction apply only deterministic resize, tensor conversion, and
normalization.

The default normalization values are a suitable engineering baseline. They
should be replaced with values calculated from calibrated mission data once it
is available.

## Model Architecture

`ai_models/terrain_classifier.py` defines `TerrainClassifier`, a compact
convolutional neural network that can train locally without downloading
pretrained weights.

The network uses four convolutional blocks. Each block has two 3 x 3
convolution layers, batch normalization, ReLU activations, and max-pooling.
The default feature widths are 32, 64, 128, and 256 channels. Adaptive average
pooling then produces a compact feature vector, dropout (0.25 by default)
reduces overfitting, and the final linear layer emits one score per dataset
class.

The number of output classes is determined from the labelled dataset. ATICM
requires at least two classes.

## Training and Evaluation

`training.py` supplies the shared train/evaluate loop. A training batch is
processed as follows:

1. Images and labels move to the selected device.
2. The CNN produces a score for each terrain class.
3. Cross-entropy loss compares the scores with the known labels.
4. Gradients are back-propagated and AdamW updates the model weights.
5. Loss, correct predictions, and accuracy are accumulated.

Validation calculates the same metrics without updating weights. Device mode
defaults to `auto`, which chooses CUDA when it is available and CPU otherwise.
The CLI exposes configuration for epochs, learning rate, weight decay, batch
size, image size, model width, dropout, data-loader workers, and random seed.

## Outputs and Provenance

Training writes results to `models/aticm/` by default:

- `best.pt`: the checkpoint with the highest validation accuracy.
- `metrics.json`: model settings and complete epoch-by-epoch metrics.

The checkpoint records the model weights, ordered class names, image size,
model configuration, epoch, and validation metrics. This lets a prediction be
connected to the precise model and preprocessing that produced it.

Prediction outputs JSON containing the source image, checkpoint, and most
probable classes. For example:

```json
{
  "image": "sample.png",
  "predictions": [
    {"class": "boulder", "confidence": 0.87},
    {"class": "crater", "confidence": 0.11}
  ]
}
```

## Commands

From the project root:

```powershell
$env:PYTHONPATH = "src"

python -m ATICM.main manifest `
  --data-dir data/processed/terrain `
  --taxonomy configs/terrain_taxonomy.json `
  --metadata-csv data/raw/terrain_observations.csv `
  --output data/interim/terrain_manifest.json

python -m ATICM.main train `
  --data-dir data/processed/terrain `
  --output-dir models/aticm `
  --epochs 20

python -m ATICM.main predict `
  --checkpoint models/aticm/best.pt `
  --image path/to/terrain_image.png
```

The metadata CSV is optional. When supplied, it must contain `relative_path`,
with values such as `train/crater/image_002.tif`; all other populated columns
(such as `asteroid_id`, `mission_id`, `instrument`, `observation_time`, or
`pixel_scale_m`) are retained in the manifest. The manifest also records image
checksums, dimensions, source format, labels, split, and taxonomy version.

Create class-aware validation metrics for a trained checkpoint:

```powershell
python -m ATICM.main evaluate `
  --checkpoint models/aticm/best.pt `
  --data-dir data/processed/terrain
```

The resulting `evaluation.json` includes accuracy, per-class precision, recall,
F1 score, support, macro averages, and a confusion matrix. Training creates
this report automatically for its best checkpoint.

Run `python -m ATICM.main train --help` or
`python -m ATICM.main predict --help` for all options.

## Module Files

| File | Responsibility |
| --- | --- |
| `config.py` | Validated data, architecture, and training configuration. |
| `loaders.py` | Dataset discovery, validation, splitting, and PyTorch data loaders. |
| `data_ingestion/manifest.py` | Taxonomy validation and image/metadata provenance manifests. |
| `preprocessing/features.py` | Training and inference image transforms. |
| `preprocessing/images.py` | Bit-depth-aware conversion of source rasters to 8-bit RGB. |
| `ai_models/terrain_classifier.py` | CNN architecture. |
| `training.py` | Metrics, device selection, train/evaluate loop, and checkpoint creation. |
| `main.py` | Command-line `manifest`, `train`, `evaluate`, and `predict` workflows. |

## Current Boundary

ATICM needs real, labelled and calibrated asteroid imagery plus independent
evaluation before its outputs can be used for scientific conclusions. Its
current output is an image-level class prediction, not a spatially referenced
terrain record.

Planned extensions include object detection and segmentation, DEM and
point-cloud geometry, calibrated spectral inputs, temporal change analysis,
and ADFS-ready outputs with coordinates and processing provenance.
