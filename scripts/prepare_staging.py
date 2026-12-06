"""Normalize raw asteroid images into a label-ready staging directory.

Reads images from ``data/raw/terrain_img/``, converts them to PNG under
``data/processed/staging/images/``, and writes:

- ``index.csv`` — one row per image with provenance and a blank
  ``label`` column to fill in before sorting into ``data/processed/terrain/``.
- ``contact_sheet.png`` — thumbnail grid with filenames for visual labelling.
- ``README.md`` — instructions for turning labels into the ATICM layout.
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "terrain_img"
STAGING_DIR = PROJECT_ROOT / "data" / "processed" / "staging"
IMAGES_DIR = STAGING_DIR / "images"
INDEX_CSV = STAGING_DIR / "index.csv"
CONTACT_SHEET = STAGING_DIR / "contact_sheet.png"

SUPPORTED_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

# Filename-based guesses only; review before use. Sample sites on Bennu were
# selected for fine regolith, so they are the strongest candidates.
SUGGESTED_LABELS = {
    "bennu-sample-site-nightingale": "smooth_regolith",
    "20200608_osiris-rex-osprey-sample-pano": "smooth_regolith",
}

TAXONOMY_CLASSES = ("boulder", "crater", "ridge", "smooth_regolith", "fracture")

THUMBNAIL_WIDTH = 320
THUMBNAIL_HEIGHT = 240
CAPTION_HEIGHT = 40
COLUMNS = 3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_name(source: Path, used: set[str]) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source.stem).strip("_") or "image"
    candidate = f"{stem}.png"
    counter = 1
    while candidate in used:
        candidate = f"{stem}_{counter}.png"
        counter += 1
    used.add(candidate)
    return candidate


def convert_image(source: Path, destination: Path) -> tuple[int, int, str]:
    with Image.open(source) as image:
        mode = image.mode
        rgb = image.convert("RGB")
        rgb.save(destination, format="PNG")
        return rgb.width, rgb.height, mode


def build_contact_sheet(rows: list[dict[str, str]]) -> None:
    rows_count = len(rows)
    lines = (rows_count + COLUMNS - 1) // COLUMNS
    sheet_width = COLUMNS * THUMBNAIL_WIDTH
    sheet_height = lines * (THUMBNAIL_HEIGHT + CAPTION_HEIGHT)
    sheet = Image.new("RGB", (sheet_width, sheet_height), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)

    for index, row in enumerate(rows):
        column = index % COLUMNS
        line = index // COLUMNS
        x = column * THUMBNAIL_WIDTH
        y = line * (THUMBNAIL_HEIGHT + CAPTION_HEIGHT)
        with Image.open(IMAGES_DIR / row["file"]) as thumb:
            thumb.thumbnail((THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT))
            offset_x = x + (THUMBNAIL_WIDTH - thumb.width) // 2
            offset_y = y + (THUMBNAIL_HEIGHT - thumb.height) // 2
            sheet.paste(thumb.convert("RGB"), (offset_x, offset_y))
        caption = row["file"][:48]
        draw.text((x + 6, y + THUMBNAIL_HEIGHT + 4), caption, fill=(230, 230, 230))

    sheet.save(CONTACT_SHEET, format="PNG")


def main() -> int:
    if not RAW_DIR.is_dir():
        print(f"Raw image directory not found: {RAW_DIR}", file=sys.stderr)
        return 1

    sources = sorted(
        path
        for path in RAW_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not sources:
        print(f"No supported images found in {RAW_DIR}", file=sys.stderr)
        return 1

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()
    rows: list[dict[str, str]] = []
    for source in sources:
        filename = safe_name(source, used_names)
        destination = IMAGES_DIR / filename
        width, height, mode = convert_image(source, destination)
        rows.append(
            {
                "file": filename,
                "source_file": source.name,
                "width_px": str(width),
                "height_px": str(height),
                "source_mode": mode,
                "sha256": sha256(destination),
                "suggested_label": next(
                    (label for key, label in SUGGESTED_LABELS.items() if source.name.startswith(key)),
                    "",
                ),
                "label": "",
            }
        )

    with INDEX_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    build_contact_sheet(rows)

    readme = STAGING_DIR / "README.md"
    readme.write_text(
        "# Staging area for labelled terrain images\n\n"
        "Images here are normalized PNG copies of `data/raw/terrain_img/`.\n"
        "They are NOT yet labelled. To build the ATICM training set:\n\n"
        "1. Open `contact_sheet.png` (or the files in `images/`) and decide a\n"
        "   terrain class for each image. Valid labels come from\n"
        "   `configs/terrain_taxonomy.json`: "
        + ", ".join(TAXONOMY_CLASSES)
        + ".\n"
        "2. Fill the `label` column in `index.csv` (or just note the mapping).\n"
        "3. Sort the files into `data/processed/terrain/train/<label>/` and\n"
        "   `data/processed/terrain/val/<label>/` (val is optional; ATICM will\n"
        "   split automatically if absent, needing >= 2 images per class).\n\n"
        "Note: whole-image labels assume each photo is dominated by one terrain\n"
        "type. Mixed scenes may need cropping before labelling.\n",
        encoding="utf-8",
    )

    print(f"Processed {len(rows)} images into {IMAGES_DIR}")
    print(f"Index: {INDEX_CSV}")
    print(f"Contact sheet: {CONTACT_SHEET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
