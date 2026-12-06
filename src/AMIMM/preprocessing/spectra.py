"""Reflectance-spectrum preprocessing for AMIMM.

TODO(spectral-calibration):
- Add wavelength-axis handling so bands are ordered by wavelength, not file order.
- Add dark-current / detector-offset correction once instrument metadata exists.
- Add continuum removal and band-depth features as optional transforms.
- Replace per-spectrum min-max normalization with calibrated reflectance once
  sensor calibration coefficients are available.
"""

from __future__ import annotations

from typing import Callable

import torch


def normalize_reflectance(spectrum: torch.Tensor) -> torch.Tensor:
    """Scale a reflectance spectrum to [0, 1] using its own min and max.

    This is a neutral placeholder. It removes absolute brightness but also
    removes albedo information that may be scientifically meaningful; replace
    with sensor-calibrated reflectance when real data is available.
    """

    low = spectrum.amin()
    high = spectrum.amax()
    if float(high - low) < 1e-8:
        return torch.zeros_like(spectrum)
    return (spectrum - low) / (high - low)


def build_spectrum_transform(band_count: int) -> Callable[[list[float]], torch.Tensor]:
    """Return a callable mapping a list of band values to a model-ready tensor.

    The output shape is ``(1, band_count)``: one channel per spectrum.
    Inputs longer than ``band_count`` are truncated; shorter inputs are
    rejected so silent misalignment cannot occur.
    """

    if band_count < 8:
        raise ValueError("band_count must be at least 8.")

    def transform(values: list[float]) -> torch.Tensor:
        if len(values) != band_count:
            raise ValueError(
                f"Expected {band_count} spectral bands, received {len(values)}."
            )
        spectrum = torch.tensor(values, dtype=torch.float32)
        return normalize_reflectance(spectrum).unsqueeze(0)

    return transform
