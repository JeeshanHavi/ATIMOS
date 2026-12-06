# AGSOM design notes

AGSOM is the temporal counterpart to ATICM and AMIMM inside ATIMOS. It
answers "what changed on the surface between observations, and is it a
hazard?"

## Core problem

Raw differencing of two asteroid images mostly measures photometric and
geometric nuisance factors — different illumination angles, phase angles,
spacecraft pointing, rotation state — rather than real surface change.
AGSOM's first engineering milestone is therefore a **registration and
photometric normalization pipeline**, not the network. Without it, any learned
"change" signal is unreliable.

## Planned analytical layers

1. **Pair preprocessing** — co-register images to a common frame, normalize
   photometry using observation metadata, mask shadow/limb boundaries.
2. **Change classification** — `ChangeDetector` (implemented skeleton)
   labels each pair with a change-event class from `configs/change_events.json`.
3. **Per-pixel change maps** — localize *where* change occurred, to be
   associated with ATICM terrain features and AMIMM mineral regions via ADFS.
4. **Dynamics estimation** — asteroid rotation state, feature tracking across
   sequences, and trajectory-relevant surface motion (future work; likely
   model-based rather than learned).

## Data contract (to be finalized)

Each observation-pair record should carry:

- before/after image references with acquisition timestamps
- instrument and calibration metadata for both observations
- registration quality metrics and the transform applied
- photometric normalization parameters (illumination, phase angle, exposure)
- change-event label (or `no_change`) with reviewer provenance
- spatial footprint so ADFS can fuse the result with terrain/spectral records

## Current boundary

The skeleton defines interfaces only. No change detection should be trusted
until registration, photometric normalization, and labelled repeat-observation
data exist. Most real pairs will be `no_change`; class imbalance must be
handled deliberately during training.
