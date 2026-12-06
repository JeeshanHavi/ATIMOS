"""Generate synthetic labelled datasets for ATICM, AMIMM, and AGSOM.

Purpose: smoke-test the full train -> predict -> ADFS -> AUDP pipeline
without real asteroid data. The patterns are deliberately distinct per
class so models can actually learn something, but they are NOT scientifically
realistic — do not draw conclusions from these models.

Outputs under ``data/processed/``:

- ``terrain_synth/{train,val}/<class>/*.png``      — ATICM
- ``spectral_synth/{train,val}/<mineral>/*.csv``   — AMIMM
- ``observations_synth/{train,val}/<event>/<pair>/{before,after}.png`` — AGSOM
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"

TERRAIN_CLASSES = ("boulder", "crater", "ridge", "smooth_regolith", "fracture")
MINERAL_CLASSES = (
    "olivine",
    "pyroxene",
    "plagioclase",
    "hydrated_phyllosilicate",
    "carbonate",
    "metal_opx",
)
CHANGE_CLASSES = (
    "no_change",
    "dust_migration",
    "micro_impact",
    "mass_movement",
    "exposure_change",
    "anomalous_change",
)

IMAGE_SIZE = 96
SPECTRAL_BANDS = 200
SPECTRAL_MIN_UM = 0.4
SPECTRAL_MAX_UM = 4.0

PER_CLASS_TERRAIN = 40
PER_CLASS_SPECTRA = 60
PER_CLASS_PAIRS = 24


# ---------------------------------------------------------------- ATICM --

def _regolith(rng: np.random.Generator, size: int = IMAGE_SIZE) -> Image.Image:
    """Smooth low-contrast regolith background."""
    noise = rng.normal(120, 14, (size, size, 3))
    image = Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8))
    return image.filter(ImageFilter.GaussianBlur(2))


def _terrain_image(rng: np.random.Generator, label: str) -> Image.Image:
    image = _regolith(rng)
    draw = ImageDraw.Draw(image)
    size = IMAGE_SIZE

    if label == "boulder":
        for _ in range(rng.integers(15, 35)):
            cx, cy = rng.integers(5, size - 5, 2)
            rx, ry = rng.integers(2, 7, 2)
            shade = int(rng.integers(150, 235))
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(shade,) * 3)
            draw.ellipse(
                [cx - rx + 1, cy - ry + 1, cx + rx + 1, cy + ry + 1],
                fill=(max(0, shade - 60),) * 3,
            )
    elif label == "crater":
        for _ in range(rng.integers(3, 7)):
            cx, cy = rng.integers(15, size - 15, 2)
            r = int(rng.integers(6, 16))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(60,) * 3, width=2)
            draw.ellipse([cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2], fill=(70,) * 3)
            draw.ellipse([cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1], outline=(190,) * 3, width=1)
    elif label == "ridge":
        angle = float(rng.uniform(0, math.pi))
        offset = float(rng.uniform(0, size))
        width = float(rng.uniform(4, 9))
        pixels = np.asarray(image).astype(np.float32)
        ys, xs = np.mgrid[0:size, 0:size]
        proj = xs * math.cos(angle) + ys * math.sin(angle)
        band = np.exp(-((proj - offset) % (width * 3) - width) ** 2 / (2 * (width / 2) ** 2))
        pixels += band[..., None] * 70
        image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    elif label == "fracture":
        for _ in range(rng.integers(3, 8)):
            x, y = int(rng.integers(0, size)), int(rng.integers(0, size))
            points = [(x, y)]
            for _ in range(int(rng.integers(4, 9))):
                x += int(rng.integers(-18, 19))
                y += int(rng.integers(-18, 19))
                points.append((int(np.clip(x, 0, size - 1)), int(np.clip(y, 0, size - 1))))
            draw.line(points, fill=(35,) * 3, width=2)
    # smooth_regolith: background only
    return image


def generate_terrain() -> None:
    for split, count in (("train", PER_CLASS_TERRAIN), ("val", PER_CLASS_TERRAIN // 2)):
        for label in TERRAIN_CLASSES:
            out = PROCESSED / "terrain_synth" / split / label
            out.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(abs(hash((split, label))) % (2**32))
            for i in range(count):
                _terrain_image(rng, label).save(out / f"{label}_{i:03d}.png")
    print(f"ATICM: {len(TERRAIN_CLASSES)} classes x {PER_CLASS_TERRAIN} train / {PER_CLASS_TERRAIN // 2} val")


# ---------------------------------------------------------------- AMIMM --

# Diagnostic absorption bands (micrometres) per mineral, as Gaussians on a
# linear continuum. Positions loosely follow real VNIR absorption features.
MINERAL_BANDS = {
    "olivine": [(1.05, 0.05, 0.05), (1.90, 0.05, 0.14)],
    "pyroxene": [(0.95, 0.04, 0.06), (2.00, 0.06, 0.16), (2.30, 0.05, 0.07)],
    "plagioclase": [(1.25, 0.08, 0.045)],
    "hydrated_phyllosilicate": [(1.90, 0.07, 0.05), (2.80, 0.10, 0.20)],
    "carbonate": [(2.35, 0.07, 0.14), (3.95, 0.09, 0.17)],
    "metal_opx": [],
}

WAVELENGTHS = np.linspace(SPECTRAL_MIN_UM, SPECTRAL_MAX_UM, SPECTRAL_BANDS)


def _spectrum(rng: np.random.Generator, label: str) -> list[float]:
    albedo = float(rng.uniform(0.15, 0.6))
    slope = float(rng.uniform(-0.08, 0.08))
    continuum = albedo * (1 + slope * (WAVELENGTHS - 1.5))
    reflectance = continuum.copy()
    for center, sigma, depth in MINERAL_BANDS[label]:
        reflectance -= depth * np.exp(-0.5 * ((WAVELENGTHS - center) / sigma) ** 2)
    if label == "metal_opx":
        reflectance = albedo * (1 + 0.25 * (WAVELENGTHS - 1.0)) + rng.normal(0, 0.005, SPECTRAL_BANDS)
    else:
        reflectance += rng.normal(0, 0.008, SPECTRAL_BANDS)
    return np.clip(reflectance, 0.0, 1.0).tolist()


def generate_spectral() -> None:
    header = [f"b{index + 1:03d}" for index in range(SPECTRAL_BANDS)]
    for split, count in (("train", PER_CLASS_SPECTRA), ("val", PER_CLASS_SPECTRA // 3)):
        for label in MINERAL_CLASSES:
            out = PROCESSED / "spectral_synth" / split / label
            out.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(abs(hash((split, label, "spec"))) % (2**32))
            for i in range(count):
                values = _spectrum(rng, label)
                with (out / f"{label}_{i:03d}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerow([f"{value:.5f}" for value in values])
    print(f"AMIMM: {len(MINERAL_CLASSES)} classes x {PER_CLASS_SPECTRA} train / {PER_CLASS_SPECTRA // 3} val")


# ---------------------------------------------------------------- AGSOM --

def _base_scene(rng: np.random.Generator) -> Image.Image:
    noise = rng.normal(110, 18, (IMAGE_SIZE, IMAGE_SIZE, 3))
    image = Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8))
    # sprinkle a few rocks so pairs have structure
    draw = ImageDraw.Draw(image)
    for _ in range(rng.integers(5, 12)):
        cx, cy = rng.integers(5, IMAGE_SIZE - 5, 2)
        r = int(rng.integers(2, 6))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(int(rng.integers(140, 220)),) * 3)
    return image.filter(ImageFilter.GaussianBlur(1))


def _apply_change(rng: np.random.Generator, before: Image.Image, label: str) -> Image.Image:
    after = np.asarray(before).astype(np.float32)
    size = IMAGE_SIZE
    draw = ImageDraw.Draw(Image.fromarray(after.astype(np.uint8)))

    if label == "no_change":
        pass
    elif label == "dust_migration":
        # brighten one side smoothly
        ys, xs = np.mgrid[0:size, 0:size]
        mask = (xs + ys) / (2 * size)
        after += (mask[..., None] * 28)
    elif label == "micro_impact":
        cx, cy = int(rng.integers(20, size - 20)), int(rng.integers(20, size - 20))
        r = int(rng.integers(4, 8))
        arr = Image.fromarray(after.astype(np.uint8))
        d = ImageDraw.Draw(arr)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(60,) * 3)
        d.ellipse([cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1], outline=(200,) * 3, width=1)
        after = np.asarray(arr).astype(np.float32)
    elif label == "mass_movement":
        # dark scar polygon
        pts = [(int(rng.integers(10, size - 30)), int(rng.integers(10, size - 30)))
               for _ in range(4)]
        arr = Image.fromarray(after.astype(np.uint8))
        ImageDraw.Draw(arr).polygon(pts, fill=(45,) * 3)
        after = np.asarray(arr).astype(np.float32)
    elif label == "exposure_change":
        # bright fresh-material patch
        cx, cy = int(rng.integers(15, size - 15)), int(rng.integers(15, size - 15))
        rx, ry = int(rng.integers(6, 14)), int(rng.integers(6, 14))
        arr = Image.fromarray(after.astype(np.uint8))
        ImageDraw.Draw(arr).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(215,) * 3)
        after = np.asarray(arr).astype(np.float32)
    elif label == "anomalous_change":
        ys, xs = np.mgrid[0:size, 0:size]
        wave = np.sin((xs + ys) / 6.0) * 25
        after += wave[..., None]
    else:
        raise ValueError(f"Unknown change label: {label}")

    if label != "no_change":
        after += rng.normal(0, 4, after.shape)
    return Image.fromarray(np.clip(after, 0, 255).astype(np.uint8))


def generate_observations() -> None:
    for split, count in (("train", PER_CLASS_PAIRS), ("val", PER_CLASS_PAIRS // 3)):
        for label in CHANGE_CLASSES:
            for pair_index in range(count):
                pair_dir = (
                    PROCESSED / "observations_synth" / split / label / f"pair_{pair_index:03d}"
                )
                pair_dir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(
                    abs(hash((split, label, pair_index, "pair"))) % (2**32)
                )
                before = _base_scene(rng)
                after = _apply_change(rng, before, label)
                before.save(pair_dir / "before.png")
                after.save(pair_dir / "after.png")
    print(f"AGSOM: {len(CHANGE_CLASSES)} classes x {PER_CLASS_PAIRS} train / {PER_CLASS_PAIRS // 3} val pairs")


def main() -> int:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    generate_terrain()
    generate_spectral()
    generate_observations()
    print(f"Synthetic datasets written under {PROCESSED}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
