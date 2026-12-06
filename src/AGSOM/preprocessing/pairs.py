"""Preprocessing for paired asteroid observations.

TODO(agsom-registration):
- Add image registration/alignment so ``before`` and ``after`` are
  co-registered to a common frame before comparison; raw frame differencing
  will mostly measure rotation and pointing drift.
- Add photometric normalization using observation metadata (illumination
  geometry, phase angle, exposure) — AGSOM must distinguish real surface
  change from lighting changes.
- Reuse ATICM's ImageNet normalization constants as the neutral baseline.
"""

from __future__ import annotations

from typing import Callable

from torchvision import transforms

# Same neutral baseline as ATICM; replace with mission-specific statistics
# once calibrated observation pairs are available.
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def build_pair_transform(image_size: int) -> Callable:
    """Return a deterministic transform applied independently to both images
    of an observation pair (resize, tensor conversion, normalization).

    No augmentation is applied to pairs by default: geometric flips would
    need to be applied identically to both images, which is handled at the
    dataset level, not here.
    """

    if image_size < 32:
        raise ValueError("image_size must be at least 32 pixels.")
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(RGB_MEAN, RGB_STD),
        ]
    )
