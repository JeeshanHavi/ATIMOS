# AMIMM design notes

AMIMM is the spectral counterpart to ATICM inside ATIMOS. ATICM answers
"what kind of terrain is in this image?"; AMIMM answers "what is this
surface made of?" at spectral resolution.

## Why a separate model

Spectral data has different structure from images: a spectrum is a 1D
reflectance vector indexed by wavelength, and its diagnostic information
lives in absorption-band shapes rather than spatial texture. Mixing spectral
and image pipelines would force both through the wrong inductive bias.

## Architecture choice

`MineralClassifier` is a 1D CNN. Convolutional filters can learn absorption
profiles (depth, width, asymmetry) at multiple scales without hand-engineered
band ratios, while remaining small enough to train on modest labelled sets.
Alternatives to evaluate once real data exists: MLP baselines, gradient
boosting on band-depth features, and pretrained spectral foundation models.

## Data contract (to be finalized)

Every spectral record should carry, at minimum:

- wavelength axis (start, step, count) or explicit band-center list
- reflectance values (calibrated where possible)
- label from `configs/mineral_taxonomy.json`
- observation metadata: instrument, acquisition time, spatial coordinates
- processing provenance: calibration steps applied

This metadata is what lets ADFS fuse AMIMM output with ATICM terrain records
and temporal observations into the Unified Asteroid Data Package.

## Current boundary

The skeleton defines interfaces and the provisional CSV format only. No
scientific claim should be drawn from AMIMM outputs until calibrated
hyperspectral data, independent validation, and ADFS integration exist.
