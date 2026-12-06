# Staging area for labelled terrain images

Images here are normalized PNG copies of `data/raw/terrain_img/`.
They are NOT yet labelled. To build the ATICM training set:

1. Open `contact_sheet.png` (or the files in `images/`) and decide a
   terrain class for each image. Valid labels come from
   `configs/terrain_taxonomy.json`: boulder, crater, ridge, smooth_regolith, fracture.
2. Fill the `label` column in `index.csv` (or just note the mapping).
3. Sort the files into `data/processed/terrain/train/<label>/` and
   `data/processed/terrain/val/<label>/` (val is optional; ATICM will
   split automatically if absent, needing >= 2 images per class).

Note: whole-image labels assume each photo is dominated by one terrain
type. Mixed scenes may need cropping before labelling.
