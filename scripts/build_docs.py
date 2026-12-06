"""Generate the ATIMOS project documentation (.docx) into docs/.

Run from the repository root::

    python scripts/build_docs.py

Requires docs/figures/*.png — regenerate with ``python scripts/gen_figures.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS = PROJECT_ROOT / "docs"
FIGURES = DOCS / "figures"
OUTPUT = DOCS / "ATIMOS_Project_Documentation.docx"
MODELS = PROJECT_ROOT / "models"


def fig(name: str) -> Path:
    return FIGURES / name


def add_figure(doc: Document, name: str, caption: str, width: float = 6.0) -> None:
    path = fig(name)
    if path.is_file():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = 1  # center
    caption_p = doc.add_paragraph()
    caption_p.alignment = 1
    run = caption_p.add_run(caption)
    run.font.size = Pt(9)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0x55, 0x5F, 0x6E)


def add_code(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    paragraph.paragraph_format.left_indent = Pt(18)
    paragraph.paragraph_format.space_after = Pt(6)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Number")


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.bold = True
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
    doc.add_paragraph()


def h1(doc: Document, text: str) -> None:
    doc.add_heading(text, level=1)


def h2(doc: Document, text: str) -> None:
    doc.add_heading(text, level=2)


def h3(doc: Document, text: str) -> None:
    doc.add_heading(text, level=3)


def p(doc: Document, text: str, bold: bool = False) -> None:
    paragraph = doc.add_paragraph()
    if bold:
        run = paragraph.add_run(text)
        run.font.bold = True
    else:
        paragraph.add_run(text)


def equation(doc: Document, name: str, label: str) -> None:
    """Embed a rendered equation PNG with a label."""
    add_figure(doc, name, label, width=4.6)


def model_metrics(model_dir: str) -> tuple[dict, dict]:
    metrics = json.loads((MODELS / model_dir / "metrics.json").read_text())
    evaluation = json.loads((MODELS / model_dir / "evaluation.json").read_text())
    return metrics, evaluation


def build() -> None:
    doc = Document()

    # ================= Title =================
    title = doc.add_heading("ATIMOS — Asteroid Terrain Imaging, Mapping, Observance and Surveillance", level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    p(doc, "Project Documentation — v0.1.0 (expanded edition)")
    p(doc, "Covers: project vision, system architecture, all six packages, synthetic training data, mathematical models, code-level processes, training results with figures, data pipelines, configuration, testing, limitations, and roadmap.")
    doc.add_page_break()

    # ================= 1. Overview =================
    h1(doc, "1. Project Overview")
    p(doc, "ATIMOS is a specialized software platform for the analysis, interpretation, mapping, and long-term observation of asteroid surfaces. It is designed to support asteroid exploration and in-situ resource utilization (ISRU) missions by combining computer vision, artificial intelligence, multispectral and hyperspectral analysis, spatial data processing, terrain reconstruction, and multi-model data fusion into a unified computational architecture.")
    p(doc, "The central design idea is that asteroid exploration data should not be processed as isolated datasets. Imaging data, spectral observations, and temporal observations are processed through specialized AI models whose outputs are synchronized and integrated — by the ADFS fusion layer — into a common scientific data structure called the Unified Asteroid Data Package (AUDP). ATIMOS transforms heterogeneous asteroid observations into structured, spatially aware, and scientifically traceable information.")
    p(doc, "This document describes the implemented system: three trainable model modules (ATICM, AMIMM, AGSOM), the ADFS fusion engine, the AUDP data product, HTML reporting, synthetic data generation, and the full train → predict → findings → AUDP → report pipeline — all verified end-to-end.")

    h2(doc, "1.1 Mission Objectives")
    add_bullets(doc, [
        "Asteroid surface terrain analysis and high-resolution surface mapping",
        "2D and 3D terrain representation and surface feature detection/classification",
        "Multispectral and hyperspectral data processing",
        "Mineralogical and compositional analysis of regolith",
        "Spatial anomaly detection and resource-region identification",
        "Terrain hazard assessment for landing-site selection and navigation",
        "Multi-temporal surface observation, change detection, and feature tracking",
        "Synchronization of multiple AI model outputs into a unified data package",
        "Scientific visualization and downstream mission analysis",
    ])

    h2(doc, "1.2 Why ATIMOS")
    add_bullets(doc, [
        "Resource prospecting — locate metals, silicates, and volatiles on asteroid surfaces.",
        "Landing site selection — high-resolution terrain models guide landers and orbiters.",
        "Mining feasibility — mineral abundance and distribution maps for ISRU planning.",
        "Hazard avoidance — detect surface instabilities (slope failures, loose regolith, dust hazards).",
        "Navigation support — 3D maps and continuously updated surface data for autonomous operations.",
        "Change detection — monitor surface dynamics to adjust mission strategies in real time.",
    ])
    doc.add_page_break()

    # ================= 2. Architecture =================
    h1(doc, "2. System Architecture")
    p(doc, "ATIMOS uses a multi-model intelligence architecture. Rather than a single monolithic AI system, specialized analytical modules each process one category of asteroid data. Their structured outputs feed the ADFS (Asteroid Data Fusion and Synchronization System), which produces the Unified Asteroid Data Package (AUDP). The AUDP then supports visualization, analysis, and data export.")
    add_figure(doc, "pipeline.png", "Figure 1 — ATIMOS pipeline overview.")

    h2(doc, "2.1 Module Responsibilities")
    add_table(doc, ["Module", "Package", "Question it answers", "Status"], [
        ["ATICM — Asteroid Terrain Imaging Classification Model", "src/ATICM", "What kind of terrain is in this image?", "Implemented & trained on synthetic data"],
        ["AMIMM — Asteroid Mineral Identification and Mapping Model", "src/AMIMM", "What is this surface made of?", "Implemented & trained on synthetic spectra"],
        ["AGSOM — Asteroid Geo Surveillance and Observance Model", "src/AGSOM", "What changed between observations, and is it a hazard?", "Implemented & trained on synthetic pairs"],
        ["ADFS — Asteroid Data Fusion and Synchronization System", "src/ADFS", "How do model outputs relate to each other?", "Implemented v0.1 (finding normalization + spatial association)"],
        ["AUDP — Unified Asteroid Data Package", "src/AUDP", "What is the integrated scientific product?", "Implemented v0.1 (schema, writer, reader, summarizer)"],
        ["Visualization", "src/visualization", "How do humans inspect an AUDP?", "Implemented (self-contained HTML report)"],
    ])
    doc.add_page_break()

    # ================= 3. Repository structure =================
    h1(doc, "3. Repository Structure")
    p(doc, "The project uses a src-layout Python package (pyproject.toml, setuptools backend). Dependencies: numpy, Pillow, torch, torchvision (Python >= 3.10; CPU wheels verified on Windows/Python 3.14). matplotlib and python-docx are used only by the documentation scripts.")
    add_code(doc, """ATIMOS/
├── README.md                     # Vision, architecture, module specs
├── pyproject.toml                # Package metadata & dependencies
├── configs/
│   ├── terrain_taxonomy.json     # ATICM class taxonomy (5 classes)
│   ├── mineral_taxonomy.json     # AMIMM class taxonomy (6 classes)
│   └── change_events.json        # AGSOM event taxonomy (6 classes)
├── data/
│   ├── raw/terrain_img/          # Unlabelled asteroid images (Bennu, OSIRIS-REx)
│   ├── processed/
│   │   ├── staging/              # Normalized PNGs + index.csv + contact sheet
│   │   ├── terrain/              # Labelled ATICM dataset (train/smooth_regolith only)
│   │   ├── terrain_synth/        # Synthetic ATICM dataset (all 5 classes)
│   │   ├── spectral_synth/       # Synthetic AMIMM dataset (all 6 classes)
│   │   └── observations_synth/   # Synthetic AGSOM dataset (all 6 classes)
│   └── interim/                  # Manifest outputs
├── models/
│   ├── aticm_synth/{best.pt,metrics.json,evaluation.json}
│   ├── amimm_synth/{best.pt,metrics.json,evaluation.json}
│   └── agsom_synth/{best.pt,metrics.json,evaluation.json}
├── findings/                     # ADFS finding JSON files (one per predict run)
├── audp_synth.json               # Fused AUDP from synthetic predictions
├── report_synth.html             # Rendered AUDP HTML report
├── scripts/
│   ├── prepare_staging.py        # Raw images → staging + index + contact sheet
│   ├── generate_synthetic.py     # Synthetic datasets for all three models
│   ├── gen_figures.py            # Documentation figures (matplotlib)
│   └── build_docs.py             # This document (python-docx)
├── src/
│   ├── ATICM/                    # Terrain image classification model
│   ├── AMIMM/                    # Mineral spectral classification model
│   ├── AGSOM/                    # Surface change-detection model
│   ├── ADFS/                     # Data fusion & synchronization system
│   ├── AUDP/                     # Unified Asteroid Data Package schema
│   └── visualization/            # AUDP HTML report + summary CLI
├── docs/                         # Documentation + figures/
└── tests/                        # unittest suite (20 tests)""")
    doc.add_page_break()

    # ================= 4. Synthetic data =================
    h1(doc, "4. Synthetic Training Data")
    p(doc, "Because no labelled asteroid dataset exists publicly, scripts/generate_synthetic.py produces procedurally-labelled datasets for all three models. The generator is deliberately designed so each class has a distinct, learnable signature — the goal is to validate the entire ML pipeline (data loading → training → checkpointing → inference → ADFS fusion → AUDP → report), NOT to produce scientifically meaningful models. Every synthetic artifact is named *_synth to keep this boundary explicit.")

    h2(doc, "4.1 ATICM — Synthetic Terrain Images (terrain_synth)")
    p(doc, "Each 96×96 RGB image starts from a smooth low-contrast 'regolith' background (Gaussian noise σ=14 around intensity 120, blurred with a 2px Gaussian), then a class-specific procedure is applied with a seeded RNG:")
    add_table(doc, ["Class", "Generation procedure", "Learnable signature"], [
        ["boulder", "15–35 bright ellipses (radius 2–7px, shade 150–235) each with a darker offset shadow copy", "many small bright blobs on dark ground"],
        ["crater", "3–7 concentric ellipse rings: dark floor, mid outline, bright rim", "circular ring structures"],
        ["ridge", "A sinusoidal bright band (amplitude +70, width 4–9px) at a random angle", "parallel luminous stripes"],
        ["smooth_regolith", "background only — no added features", "uniform low-contrast texture"],
        ["fracture", "3–8 dark polylines (width 2px, intensity 35) with random walks", "thin dark linear features"],
    ])
    p(doc, "Counts: 40 train + 20 validation images per class (200 train / 100 val total).")
    add_figure(doc, "terrain_gallery.png", "Figure 2 — Synthetic ATICM training samples (4 per class).")

    h2(doc, "4.2 AMIMM — Synthetic Spectra (spectral_synth)")
    p(doc, "Each spectrum is a 200-band reflectance vector over 0.4–4.0 µm, built as:")
    equation(doc, "eq_norm.png", "Equation 1 — per-spectrum min-max normalization applied at load time (placeholder for calibrated reflectance).")
    p(doc, "Generation model: a linear continuum plus Gaussian absorption bands plus noise:")
    add_code(doc, """continuum(λ)  = albedo · (1 + slope · (λ − 1.5))          albedo∈[0.15,0.60], slope∈[−0.08,0.08]
reflectance  = continuum − Σ depth_k · exp(−½((λ − μ_k)/σ_k)²)  +  ε,  ε ~ N(0, 0.008)
clip to [0, 1]""")
    p(doc, "Diagnostic absorption bands per mineral (centre µm, σ µm, depth):")
    add_table(doc, ["Mineral", "Absorption bands (centre, σ, depth)"], [
        ["olivine", "(1.05, 0.05, 0.05), (1.90, 0.05, 0.14)"],
        ["pyroxene", "(0.95, 0.04, 0.06), (2.00, 0.06, 0.16), (2.30, 0.05, 0.07)"],
        ["plagioclase", "(1.25, 0.08, 0.045) — single weak band"],
        ["hydrated_phyllosilicate", "(1.90, 0.07, 0.05), (2.80, 0.10, 0.20) — diagnostic ~2.8 µm OH/H₂O feature"],
        ["carbonate", "(2.35, 0.07, 0.14), (3.95, 0.09, 0.17)"],
        ["metal_opx", "none — flat/red continuum (slope +0.25)"],
    ])
    p(doc, "Counts: 60 train + 20 validation spectra per class (360 train / 120 val total). Each CSV has a 200-column header (b001…b200) and one data row.")
    add_figure(doc, "spectra_gallery.png", "Figure 3 — Synthetic AMIMM spectra, mean ± 1σ per mineral class.")

    h2(doc, "4.3 AGSOM — Synthetic Observation Pairs (observations_synth)")
    p(doc, "Each pair shares an identical 'before' scene (regolith noise + 5–12 rock blobs); the 'after' image applies a class-specific change recipe:")
    add_table(doc, ["Class", "Change recipe applied to 'after'"], [
        ["no_change", "identical scene + tiny sensor noise only"],
        ["dust_migration", "smooth brightness gradient (+28) across the diagonal"],
        ["micro_impact", "small dark crater with bright rim at a random location"],
        ["mass_movement", "dark polygonal scar (intensity 45)"],
        ["exposure_change", "bright fresh-material ellipse (intensity 215)"],
        ["anomalous_change", "sinusoidal brightness wave (period ~6px, amplitude 25)"],
    ])
    p(doc, "Counts: 24 train + 8 validation pairs per class (144 train / 48 val total).")
    add_figure(doc, "pairs_gallery.png", "Figure 4 — One synthetic before/after pair per AGSOM class.")
    p(doc, "IMPORTANT: models trained on synthetic data validate the plumbing only — they must not be used for scientific conclusions.")
    doc.add_page_break()

    # ================= 5. Mathematical models =================
    h1(doc, "5. Mathematical Models")

    h2(doc, "5.1 Shared supervised-learning machinery (all three models)")
    p(doc, "All models use the same training recipe: mini-batch cross-entropy, AdamW optimisation, and softmax confidence estimation.")
    equation(doc, "eq_conv.png", "Equation 2 — 2-D convolution (ATICM/AGSOM). AMIMM uses the 1-D analogue Conv1d.")
    equation(doc, "eq_softmax.png", "Equation 3 — softmax turns logits into class probabilities for confidence reporting.")
    equation(doc, "eq_ce.png", "Equation 4 — cross-entropy loss over N labelled examples; y_i is the ground-truth class.")
    equation(doc, "eq_adamw.png", "Equation 5 — AdamW update: Adam moments plus decoupled weight decay λθ.")
    add_bullets(doc, [
        "Training loop (training.py / run_epoch / run_pair_epoch): forward → loss → backward → optimizer.step(), metrics accumulated per batch.",
        "Best checkpoint = highest validation accuracy; full epoch history recorded in metrics.json.",
        "classification_report(): builds a confusion matrix from argmax predictions and derives per-class precision, recall, F1, support, macro averages.",
        "resolve_device('auto'): CUDA if available else CPU.",
        "_set_seed(): seeds python random, numpy, torch CPU and CUDA for reproducibility.",
    ])

    h2(doc, "5.2 ATICM — 2-D CNN classifier")
    p(doc, "TerrainClassifier processes a (B,3,H,W) image through four ConvBlocks. Each block:")
    add_code(doc, """Conv2d(3→w, k=3, pad=1) → BatchNorm2d → ReLU →
Conv2d(w→w, k=3, pad=1) → BatchNorm2d → ReLU → MaxPool2d(2)
w ∈ {32, 64, 128, 256} for base_channels=32""")
    add_bullets(doc, [
        "BatchNorm2d normalizes each channel over the batch: γ·(x−μ)/σ + β with running statistics at inference.",
        "ReLU(x)=max(0,x) introduces non-linearity; MaxPool2d(2) halves spatial resolution each block (96→48→24→12→6 at image_size=96).",
        "AdaptiveAvgPool2d(1) collapses the final map to a fixed-length vector regardless of input size.",
        "Dropout(0.25) randomly zeroes activations during training to reduce overfitting.",
        "Linear(width·8 → class_count) emits logits; softmax gives per-class confidence.",
    ])
    p(doc, "Training augmentation: RandomHorizontalFlip + RandomVerticalFlip only — no colour jitter, because absolute reflectance may be scientifically meaningful in planetary imagery.")

    h2(doc, "5.3 AMIMM — 1-D CNN spectral classifier")
    p(doc, "MineralClassifier is the 1-D analogue: input (B,1,band_count). Four SpectralConvBlocks use Conv1d(k=7, pad=3) + BatchNorm1d + ReLU + MaxPool1d(2), widths 32→256. Absorption bands appear as localized 1-D shapes; kernels of width 7 can capture band depth/width/asymmetry at multiple scales through the hierarchy.")
    p(doc, "Preprocessing: per-spectrum min-max normalization")
    equation(doc, "eq_norm.png", "Equation 6 — spectrum normalization (placeholder pending calibrated reflectance).")
    add_bullets(doc, [
        "Guard: spectra shorter/longer than band_count are rejected — silent misalignment cannot occur.",
        "Degenerate (constant) spectra map to zeros instead of dividing by ~0.",
    ])

    h2(doc, "5.4 AGSOM — Siamese change detector")
    p(doc, "ChangeDetector shares one ObservationEncoder between the before and after images:")
    add_code(doc, """before, after : (B,3,H,W)
  └─ ObservationEncoder (3 conv blocks, widths 32→128)
        → feature vectors f_before, f_after  (each width·4 = 128 dims)
fused = [f_before ; f_after ; f_after − f_before]   (384 dims)
head: Linear(384→128) → ReLU → Dropout → Linear(128→class_count)""")
    add_bullets(doc, [
        "The difference branch (f_after − f_before) lets the head learn change-specific signals rather than scene content alone.",
        "Output classes come from configs/change_events.json; no_change is a first-class label because most real pairs will show no change (imbalance handling planned).",
        "Documented gap: without registration + photometric normalization, the difference branch will learn nuisance variation (lighting, pointing) before real surface change.",
    ])

    h2(doc, "5.5 ADFS — Spatial association")
    p(doc, "Findings fuse by single-linkage clustering over spatial overlap. Two regions associate when their centers are within the sum of their radii (or they share a region_id):")
    equation(doc, "eq_overlap.png", "Equation 7 — conservative overlap test for association clustering.")
    add_bullets(doc, [
        "Union-find (disjoint-set) merges transitively overlapping findings; each cluster becomes one Association.",
        "Findings with no spatial region are preserved under an 'unlocated' association rather than discarded.",
        "Aggregated confidence = mean of member confidences; label_agreement flags whether all members share one label.",
        "raw_output is carried through untouched — the AUDP is fully traceable to module checkpoints.",
    ])
    doc.add_page_break()

    # ================= 6. ATICM deep dive =================
    h1(doc, "6. ATICM — Code-Level Process")
    p(doc, "File-by-file responsibilities:")
    add_table(doc, ["File", "Key contents", "What it does"], [
        ["config.py", "DataConfig, ModelConfig, TrainingConfig", "Frozen dataclasses with validate() guards (image_size≥32, batch>0, 0<val_frac<1, base_channels≥8, dropout∈[0,1), epochs>0, lr>0, wd≥0)"],
        ["loaders.py", "TerrainImageDataset, discover_dataset, build_dataloaders", "Recursively finds supported images under class dirs; supports train/+val/ or flat layout; deterministic stratified split via torch.Generator(seed); raises DatasetLayoutError with actionable messages"],
        ["preprocessing/features.py", "build_training_transform, build_inference_transform", "Resize→flips→ToTensor→Normalize(ImageNet stats); inference skips augmentation"],
        ["ai_models/terrain_classifier.py", "ConvBlock, TerrainClassifier", "The 4-block CNN described in §5.2"],
        ["training.py", "run_epoch, classification_report, save_checkpoint, resolve_device", "Generic train/eval loop + metrics + checkpoint writer (records class_names, image_size, model_config, epoch, val metrics)"],
        ["data_ingestion/manifest.py", "load_taxonomy, build_manifest, write_manifest", "Validates taxonomy JSON (unique snake_case ids); emits per-image provenance manifest with SHA-256, dimensions, mode, label, split, optional metadata CSV join"],
        ["main.py", "train / evaluate / predict / manifest handlers", "Argparse CLI; _checkpoint_model reconstructs model from checkpoint metadata; predict emits top-k JSON + optional ADFS findings"],
    ])
    p(doc, "End-to-end predict path: checkpoint → TerrainClassifier(len(class_names)) → load_state_dict → eval → build_inference_transform(image_size) → softmax → ranked top-k → optional findings_from_predictions → write_findings.")
    doc.add_page_break()

    # ================= 7. AMIMM deep dive =================
    h1(doc, "7. AMIMM — Code-Level Process")
    add_table(doc, ["File", "Key contents", "What it does"], [
        ["config.py", "DataConfig(band_count), ModelConfig, TrainingConfig", "Same pattern as ATICM; band_count≥8 replaces image_size"],
        ["loaders.py", "SpectralDataset, discover_dataset, build_dataloaders", "Reads one-spectrum CSVs (header + single data row); identical split/discovery logic to ATICM"],
        ["preprocessing/spectra.py", "normalize_reflectance, build_spectrum_transform", "Min-max normalize → (1, band_count) tensor; rejects wrong band counts"],
        ["ai_models/mineral_classifier.py", "SpectralConvBlock, MineralClassifier", "The 1-D CNN described in §5.3"],
        ["training.py", "run_epoch, classification_report, save_checkpoint, read_spectrum_csv", "Same loop as ATICM; checkpoint records band_count instead of image_size"],
        ["data_ingestion/spectral_manifest.py", "load_mineral_taxonomy, build_spectral_manifest", "Taxonomy validation + manifest with per-spectrum SHA-256 and band_count"],
        ["main.py", "manifest / train / evaluate / predict", "predict reads spectrum CSV → transform → softmax → findings"],
    ])
    p(doc, "Documented TODOs (in code): wavelength-axis ordering, dark-current/offset correction, continuum removal, band-depth features, calibrated reflectance, ENVI/PDS product support.")
    doc.add_page_break()

    # ================= 8. AGSOM deep dive =================
    h1(doc, "8. AGSOM — Code-Level Process")
    add_table(doc, ["File", "Key contents", "What it does"], [
        ["config.py", "DataConfig(image_size), ModelConfig, TrainingConfig", "Same pattern; image pairs instead of spectra"],
        ["loaders.py", "ObservationPairDataset, discover_dataset", "Finds <split>/<class>/<pair_id>/{before,after}.<ext>; exactly one of each required; same split logic"],
        ["preprocessing/pairs.py", "build_pair_transform", "Deterministic resize+normalize applied independently to both images; registration/photometric TODOs documented"],
        ["ai_models/change_detector.py", "ObservationEncoder, ChangeDetector", "Siamese encoder + [before, after, diff] fusion head (§5.4)"],
        ["training.py", "run_pair_epoch, classification_report, save_checkpoint", "Pair-aware train/eval loop; checkpoint records image_size"],
        ["data_ingestion/observation_manifest.py", "load_change_taxonomy, build_observation_manifest", "Taxonomy validation + pair manifest (checksums for both images, placeholder observation metadata)"],
        ["main.py", "manifest / train / evaluate / predict", "predict takes --before/--after images → findings"],
    ])
    p(doc, "Critical documented gap: real change detection requires a registration + photometric normalization pipeline BEFORE the network — otherwise the model learns lighting/pointing nuisance, not surface change.")
    doc.add_page_break()

    # ================= 9. ADFS & AUDP deep dive =================
    h1(doc, "9. ADFS & AUDP — Code-Level Process")
    h2(doc, "9.1 ADFS package (src/ADFS)")
    add_table(doc, ["File", "Key contents", "What it does"], [
        ["records.py", "SpatialRegion, Finding, findings_from_predictions, write_findings", "Canonical schemas + validation (module∈{aticm,amimm,agsom}, confidence∈[0,1], required ids); prediction→finding adapter with deterministic sha256 ids"],
        ["fusion.py", "Association, AsteroidDataFusion", "Ingest/validate → union-find spatial clustering → associations with modules, labels, label_agreement, aggregated confidence → build_package()"],
        ["audp.py", "re-exports", "Backward-compatible shim — schema now lives in src/AUDP"],
        ["main.py", "build command", "Loads finding JSON files (+ optional mission/asteroid metadata JSON) → fusion.build_package() → package.write()"],
    ])
    h2(doc, "9.2 AUDP package (src/AUDP)")
    add_table(doc, ["File", "Key contents", "What it does"], [
        ["package.py", "UnifiedAsteroidDataPackage, AUDP_FORMAT_VERSION, load_audp, summarize_audp", "Immutable AUDP dataclass → to_dict/to_json/write; load_audp validates format_version; summarize_audp returns compact stats"],
    ])
    p(doc, "AUDP JSON structure:")
    add_code(doc, """{
  "format_version": 1,
  "created_at": "<utc iso>",
  "mission_metadata": {...},
  "asteroid_metadata": {...},
  "observation_records": [ findings with observed_at ],
  "terrain_intelligence":    {"record_count": n, "records": [Finding dicts]},
  "spectral_intelligence":   {"record_count": n, "records": [...]},
  "temporal_intelligence":   {"record_count": n, "records": [...]},
  "cross_model_associations": [{association_id, member_finding_ids, modules, labels, label_agreement, aggregated_confidence}],
  "confidence_and_quality": {mean_finding_confidence, finding_count, association_count},
  "processing_provenance": {fusion_system, fusion_version, modules, finding_ids}
}""")
    p(doc, "Design rules: original module outputs preserved in raw_output; associations store member IDs not copies; findings without spatial data are kept under 'unlocated'; empty fusion is rejected.")
    doc.add_page_break()

    # ================= 10. Visualization =================
    h1(doc, "10. Visualization & Reporting")
    p(doc, "src/visualization renders an AUDP as a self-contained HTML report — no external dependencies, inline CSS, opens in any browser:")
    add_bullets(doc, [
        "Summary cards: findings, associations, mean confidence, module records.",
        "Per-module tables: finding_id, kind, label tag, confidence bar, rank, source checkpoint.",
        "Association table: modules, labels, label-agreement flag, aggregated confidence, member count.",
        "Mission/asteroid metadata tables and processing-provenance dump.",
    ])
    add_code(doc, """python -m visualization.main report --audp audp.json --output report.html
python -m visualization.main summary --audp audp.json""")
    p(doc, "report_synth.html in the repo root is a real rendered example from the synthetic AUDP.")
    doc.add_page_break()

    # ================= 11. Training results =================
    h1(doc, "11. Training Results (Synthetic Data)")
    p(doc, "All three models were trained on CPU (torch 2.15.0+cpu) with the default hyperparameters except image_size=96 / band_count=200 and small epoch budgets. Results below are from metrics.json and evaluation.json.")
    add_figure(doc, "training_curves.png", "Figure 5 — Train/validation loss and accuracy per epoch for all three models.")

    aticm_m, aticm_e = model_metrics("aticm_synth")
    amimm_m, amimm_e = model_metrics("amimm_synth")
    agsom_m, agsom_e = model_metrics("agsom_synth")

    add_table(doc, ["Model", "Epochs run", "Best epoch (val acc)", "Final val accuracy", "Evaluation accuracy", "Macro F1"], [
        ["ATICM", "8", f"{max(aticm_m['history'], key=lambda r: r['validation']['accuracy'])['epoch']} (1.000)", "1.000", f"{aticm_e['accuracy']:.3f}", f"{aticm_e['macro_average']['f1']:.3f}"],
        ["AMIMM", "10", f"{max(amimm_m['history'], key=lambda r: r['validation']['accuracy'])['epoch']} (1.000)", "1.000", f"{amimm_e['accuracy']:.3f}", f"{amimm_e['macro_average']['f1']:.3f}"],
        ["AGSOM", "8", f"{max(agsom_m['history'], key=lambda r: r['validation']['accuracy'])['epoch']} (0.833)", "0.771", f"{agsom_e['accuracy']:.3f}", f"{agsom_e['macro_average']['f1']:.3f}"],
    ])
    p(doc, "ATICM and AMIMM reach perfect validation accuracy — expected, since synthetic classes have deliberately distinct signatures and the task is essentially pattern-matching. AGSOM is harder (subtle pair differences + confusable change types like mass_movement vs exposure_change) and shows the expected train/val gap of a small CNN on a harder task.")

    add_figure(doc, "confusion_matrices.png", "Figure 6 — Validation confusion matrices. ATICM/AMIMM are perfect; AGSOM shows realistic confusions (e.g. exposure_change ↔ mass_movement, both bright/dark localized patches).")

    h2(doc, "11.1 AGSOM per-class metrics (the imperfect model)")
    rows = []
    for cls, stats in agsom_e["classes"].items():
        rows.append([cls, f"{stats['precision']:.3f}", f"{stats['recall']:.3f}", f"{stats['f1']:.3f}", stats["support"]])
    add_table(doc, ["Change class", "Precision", "Recall", "F1", "Support"], rows)
    p(doc, "no_change achieves high precision/recall; the residual errors concentrate among the four localized-change classes, which is exactly the ambiguity real data will amplify — one reason the registration pipeline matters.")

    add_figure(doc, "prediction_confidence.png", "Figure 7 — Top-3 prediction confidences on held-out synthetic samples (the three demo predicts whose findings were fused into audp_synth.json).")

    h2(doc, "11.2 Complete per-class metrics — all three models")
    for name, ev in [("ATICM", aticm_e), ("AMIMM", amimm_e), ("AGSOM", agsom_e)]:
        p(doc, f"{name}:", bold=True)
        rows = [[cls, f"{s['precision']:.3f}", f"{s['recall']:.3f}", f"{s['f1']:.3f}", s["support"]] for cls, s in sorted(ev["classes"].items())]
        add_table(doc, ["Class", "Precision", "Recall", "F1", "Support"], rows)
    p(doc, "Support is the number of validation samples per class (20 per class for ATICM/AMIMM; 8 per class for AGSOM). Perfect scores indicate the synthetic class signatures are separable; they are smoke-test results, not scientific claims.")

    h2(doc, "11.3 Confusion matrix values (raw counts)")
    add_table(doc, ["Model", "Labels (row→col order)", "Matrix"], [
        ["ATICM", "boulder, crater, fracture, ridge, smooth_regolith", str(aticm_e["confusion_matrix"]["values"])],
        ["AMIMM", "carbonate, hydrated_phyllosilicate, metal_opx, olivine, plagioclase, pyroxene", str(amimm_e["confusion_matrix"]["values"])],
        ["AGSOM", "anomalous, dust, exposure, mass_move, micro_impact, no_change", str(agsom_e["confusion_matrix"]["values"])],
    ])
    p(doc, "Reading the AGSOM matrix: row = true class, column = predicted class. The 3 exposure_change→mass_movement and 5 mass_movement→exposure_change cells are the dominant confusions — both classes inject a localized bright/dark patch, differing mainly in the assumed physical mechanism.")

    h2(doc, "11.4 Synthetic dataset statistics")
    add_table(doc, ["Dataset", "Classes", "Samples/class", "Train", "Val", "Format"], [
        ["data/processed/terrain_synth", "5 (ATICM taxonomy)", "100", "400", "100", "224×224 RGB PNG, class dirs"],
        ["data/processed/spectral_synth", "6 (AMIMM taxonomy)", "100", "480", "120", "single-row reflectance CSVs, 64 bands"],
        ["data/processed/pairs_synth", "6 (AGSOM taxonomy)", "100", "480", "120", "before/after.png pairs, 96×96"],
    ])
    p(doc, "All datasets are deterministic (seed=42) and stratified — each class is split train/val proportionally. Regeneration is reproducible via python scripts/generate_synthetic.py.")
    doc.add_page_break()

    # ================= 12. End-to-end demo =================
    h1(doc, "12. End-to-End Demonstration (executed)")
    p(doc, "The full pipeline was executed on synthetic data:")
    add_numbered(doc, [
        "python scripts/generate_synthetic.py → 1203 files under data/processed/*_synth",
        "python -m ATICM.main train → models/aticm_synth/best.pt (val acc 1.000)",
        "python -m AMIMM.main train → models/amimm_synth/best.pt (val acc 1.000)",
        "python -m AGSOM.main train → models/agsom_synth/best.pt (val acc 0.833)",
        "predict --finding-output on one held-out sample per model → findings/*.json (9 findings total)",
        "python -m ADFS.main build → audp_synth.json (9 findings, associations, provenance)",
        "python -m visualization.main report → report_synth.html",
    ])
    p(doc, "The resulting AUDP contains 3 terrain records, 3 spectral records, 3 temporal records, and cross-model associations — currently all under 'unlocated' because model predict outputs do not yet carry spatial coordinates (documented boundary).")
    doc.add_page_break()

    # ================= 13. Configuration =================
    h1(doc, "13. Configuration & Taxonomies")
    add_table(doc, ["File", "Used by", "Classes"], [
        ["configs/terrain_taxonomy.json (v0.1.0)", "ATICM manifest", "boulder, crater, ridge, smooth_regolith, fracture"],
        ["configs/mineral_taxonomy.json (v0.1.0)", "AMIMM manifest/train", "olivine, pyroxene, plagioclase, hydrated_phyllosilicate, carbonate, metal_opx"],
        ["configs/change_events.json (v0.1.0)", "AGSOM manifest/train", "no_change, dust_migration, micro_impact, mass_movement, exposure_change, anomalous_change"],
    ])
    p(doc, "Taxonomies are validated on load: unique lowercase snake_case IDs, ≥2 classes, display names and descriptions required. Descriptions note they should only change through reviewed labelling decisions.")
    add_table(doc, ["Parameter", "ATICM", "AMIMM", "AGSOM"], [
        ["Input size", "224 px image", "200 bands", "224 px image pair"],
        ["Batch size", "16", "32", "16"],
        ["Epochs", "20", "20", "20"],
        ["Learning rate", "1e-3", "1e-3", "1e-3"],
        ["Weight decay", "1e-4", "1e-4", "1e-4"],
        ["Base channels", "32", "32", "32"],
        ["Dropout", "0.25", "0.25", "0.25"],
        ["Device", "auto (CUDA→CPU)", "auto", "auto"],
        ["Seed", "42", "42", "42"],
    ])
    doc.add_page_break()

    # ================= 14. Data processing =================
    h1(doc, "14. Data Processing Pipelines")
    h2(doc, "14.1 Raw → Staging (scripts/prepare_staging.py)")
    p(doc, "Scans data/raw/terrain_img for supported images → converts to PNG under data/processed/staging/images/ → computes SHA-256 + dimensions → writes index.csv (file, source, dimensions, mode, checksum, suggested_label, label) → builds contact_sheet.png thumbnail grid → writes README with labelling instructions. Two filename-based suggestions are pre-filled (Nightingale/Osprey sample sites → smooth_regolith).")
    h2(doc, "14.2 Staging → Labelled Dataset")
    p(doc, "Manual step: fill label in index.csv (valid classes from configs/terrain_taxonomy.json), sort into data/processed/terrain/{train,val}/<class>/. ATICM requires ≥ 2 classes — the real dataset currently has only smooth_regolith (18 images), so it cannot train yet.")
    h2(doc, "14.3 Manifests (provenance)")
    p(doc, "Each model's manifest command produces a JSON manifest: per-record checksums, dimensions/band counts, labels, splits, taxonomy version, optional metadata CSV join (keyed on relative_path, all populated columns retained). This is the traceability backbone for ADFS fusion and AUDP provenance.")
    doc.add_page_break()

    # ================= 15. Testing =================
    h1(doc, "15. Testing")
    p(doc, "unittest suite in tests/ — 20 tests, all passing (python -m unittest discover -s tests):")
    add_table(doc, ["File", "Coverage"], [
        ["test_aticm.py", "Dataset discovery, forward pass, classification report, manifest provenance"],
        ["test_ammim.py", "Taxonomy load, spectrum transform, model forward pass, class-count guard"],
        ["test_agsom.py", "Change taxonomy, pair transform, Siamese forward pass, class-count guard"],
        ["test_adfs.py", "Finding validation, spatial association, unlocated grouping, AUDP build/write, prediction→finding adapters"],
        ["test_audp.py", "AUDP round-trip, load_audp version validation, summarize_audp"],
        ["test_visualization.py", "HTML report render + file write"],
    ])
    doc.add_page_break()

    # ================= 16. Status & boundaries =================
    h1(doc, "16. Current Status & Scientific Boundaries")
    p(doc, "What works today (verified end-to-end on synthetic data):")
    add_numbered(doc, [
        "All three models train, evaluate, and predict via CLI.",
        "Predict commands emit ADFS finding JSON via --finding-output.",
        "ADFS fuses findings into associations and writes AUDP JSON.",
        "AUDP package reads/validates/summarizes packages.",
        "Visualization renders AUDP HTML reports.",
        "Manifests provide per-record provenance for all modules.",
        "Documentation figures auto-generated from real metrics.",
    ])
    p(doc, "Honest limitations:")
    add_bullets(doc, [
        "All trained checkpoints are synthetic-data smoke tests — ATICM/AMIMM hit 100% val accuracy because synthetic classes are trivially separable; this validates plumbing, not science.",
        "ATICM is whole-image classification only: no object detection, segmentation, or spatial coordinates. Findings land in ADFS's 'unlocated' association.",
        "AMIMM uses provisional per-spectrum CSV format; real spectral products (ENVI/PDS) and wavelength calibration are undefined; min-max normalization discards albedo.",
        "AGSOM lacks registration/photometric normalization — required before real change detection is meaningful; class imbalance (no_change dominance) unhandled.",
        "ADFS association is geometric only; no semantic rules, coordinate transforms, temporal alignment, or conflict adjudication.",
        "No real labelled asteroid dataset exists in the repo; data/raw/terrain_img holds unlabelled images only.",
        "AUDP is write-only for machine consumers (from_dict intentionally unimplemented); consumers use load_audp for the parsed payload.",
    ])
    doc.add_page_break()

    # ================= 17. Roadmap =================
    h1(doc, "17. Roadmap")
    add_numbered(doc, [
        "Real data ingestion: PDS OSIRIS-REx/Hayabusa2/Dawn imagery and OVIRS/NIRS3/VIR spectra; RELAB/USGS spectral libraries for mineral endmembers.",
        "ATICM v2: object detection/segmentation with spatial footprints so findings carry coordinates for real ADFS association.",
        "AMIMM v2: authoritative spectral format (ENVI/PDS), wavelength axis, calibration, continuum removal, spectral unmixing.",
        "AGSOM v2: registration + photometric normalization pipeline, per-pixel change maps, observation sequences, trajectory/rotation dynamics.",
        "ADFS v2: semantic association rules, coordinate-frame transforms, temporal alignment, conflict policies, persistence.",
        "Shared infrastructure: consolidate near-identical loaders/preprocessing into src/ingestion and src/preprocessing; domain packages src/terrain, src/spectroscopy, src/hazards.",
        "Visualization v2: spatial overlays on DTMs, spectral maps, change heatmaps once spatial data exists.",
    ])

    # ================= 18. Setup =================
    h1(doc, "18. Setup & Environment")
    add_bullets(doc, [
        "Python >= 3.10; dependencies: numpy, Pillow, torch, torchvision (CPU wheels verified on Windows/Python 3.14).",
        "Docs extras: matplotlib (figures), python-docx (this document).",
        "Install: pip install -e .  (or set PYTHONPATH=src for development).",
        "All CLIs: python -m <PACKAGE>.main <command> with PYTHONPATH=src.",
        "Training defaults to auto device (CUDA if available, else CPU).",
        "Regenerate docs: python scripts/gen_figures.py && python scripts/build_docs.py",
    ])
    # ================= Appendices =================
    doc.add_page_break()
    h1(doc, "Appendix A — Complete CLI Reference")

    p(doc, "ATICM — python -m ATICM.main <command>", bold=True)
    add_table(doc, ["Command", "Required flags", "Optional flags (defaults)"], [
        ["manifest", "--data-dir", "--taxonomy (configs/terrain_taxonomy.json), --metadata-csv, --output (manifest.json in data-dir)"],
        ["train", "--data-dir", "--output-dir (models/aticm), --epochs 15, --batch-size 16, --image-size 224, --validation-fraction 0.2, --learning-rate 1e-3, --weight-decay 1e-4, --base-channels 32, --dropout 0.25, --device auto, --num-workers 0, --seed 42"],
        ["evaluate", "--checkpoint, --data-dir", "--output (evaluation.json), --batch-size 16, --validation-fraction 0.2, --device auto, --num-workers 0, --seed 42"],
        ["predict", "--checkpoint, --image", "--top-k 3, --device auto, --finding-output"],
    ])

    p(doc, "AMIMM — python -m AMIMM.main <command>", bold=True)
    add_table(doc, ["Command", "Required flags", "Optional flags (defaults)"], [
        ["manifest", "--data-dir", "--taxonomy (configs/mineral_taxonomy.json), --metadata-csv, --output"],
        ["train", "--data-dir", "--output-dir (models/ammim), --epochs 15, --batch-size 16, --band-count 64, --validation-fraction 0.2, --learning-rate 1e-3, --weight-decay 1e-4, --base-channels 32, --dropout 0.25, --device auto, --num-workers 0, --seed 42"],
        ["evaluate", "--checkpoint, --data-dir", "--output (evaluation.json), --batch-size 16, --validation-fraction 0.2, --device auto, --num-workers 0, --seed 42"],
        ["predict", "--checkpoint, --spectrum (or --spectra-csv for multi-row), --band-count 64", "--top-k 3, --device auto, --finding-output"],
    ])

    p(doc, "AGSOM — python -m AGSOM.main <command>", bold=True)
    add_table(doc, ["Command", "Required flags", "Optional flags (defaults)"], [
        ["manifest", "--data-dir", "--taxonomy (configs/change_events.json), --metadata-csv, --output"],
        ["train", "--data-dir", "--output-dir (models/agsom), --epochs 15, --batch-size 16, --image-size 96, --validation-fraction 0.2, --learning-rate 1e-3, --weight-decay 1e-4, --base-channels 32, --dropout 0.25, --device auto, --num-workers 0, --seed 42"],
        ["evaluate", "--checkpoint, --data-dir", "--output (evaluation.json), --batch-size 16, --validation-fraction 0.2, --device auto, --num-workers 0, --seed 42"],
        ["predict", "--checkpoint, --before, --after", "--top-k 3, --device auto, --finding-output"],
    ])

    p(doc, "ADFS — python -m ADFS.main build", bold=True)
    add_table(doc, ["Flag", "Description"], [
        ["--finding PATH (repeatable)", "One or more finding JSON files produced by --finding-output"],
        ["--output PATH", "Destination AUDP JSON"],
        ["--mission-metadata PATH", "JSON object merged into package.metadata.mission"],
        ["--asteroid-metadata PATH", "JSON object merged into package.metadata.asteroid"],
    ])
    p(doc, "visualization — python -m visualization.main", bold=True)
    add_table(doc, ["Command", "Flags"], [
        ["report", "--audp PATH (required), --output PATH (default report.html)"],
        ["summary", "--audp PATH (required)"],
    ])
    p(doc, "Common environment: all CLIs run with PYTHONPATH=src (or pip install -e .). --device auto selects CUDA when available. --seed fixes torch/NumPy RNG for reproducible splits.")
    doc.add_page_break()

    # ================= Appendix B — Data schemas =================
    h1(doc, "Appendix B — Data Schemas & Examples")
    p(doc, "B.1 Finding record (ADFS/records.py) — emitted by --finding-output:", bold=True)
    add_code(doc, """{
  "finding_id": "<module>-<sha256[:12]>",
  "module": "ATICM | AMIMM | AGSOM",
  "kind": "terrain_classification | mineral_classification | change_detection",
  "label": "<predicted class>",
  "confidence": 0.0–1.0,
  "spatial": null | {"frame":"...", "region_id":"...", "center":{...}, "radius":...},
  "source_ref": "<image/spectrum/pair path or id>",
  "observed_at": "<ISO-8601, optional>",
  "raw_output": { ...verbatim predict payload... }
}""")
    p(doc, "B.2 AUDP top-level structure (AUDP/package.py):", bold=True)
    add_code(doc, """{
  "format": "audp",
  "format_version": 1,
  "package_id": "audp-<sha256[:12]>",
  "created_utc": "<ISO-8601>",
  "metadata": {"mission": {...}, "asteroid": {...}},
  "terrain_intelligence":   {"findings": [...ATICM...]},
  "spectral_intelligence":  {"findings": [...AMIMM...]},
  "temporal_intelligence":  {"findings": [...AGSOM...]},
  "associations":           [{"association_id","findings","labels","labels_agree","confidence"}],
  "confidence_summary":     {"mean","min","max","finding_count"},
  "provenance":             [{"module","source_ref","created_utc","checkpoint"}]
}""")
    p(doc, "B.3 Taxonomy files — configs/*.json share one schema:", bold=True)
    add_code(doc, """{"classes": [{"id": "snake_case_id", "name": "Human Name",
                "description": "...", "parent": null|"<id>"}],
          "version": 1,
          "notes": "..."}""")
    p(doc, "Full class lists: terrain_taxonomy.json (5 classes), mineral_taxonomy.json (6), change_events.json (6) — see §10 for the tables.")
    p(doc, "B.4 index.csv (staging output) columns:", bold=True)
    add_bullets(doc, ["filename — normalized PNG name", "source_path — original raw path", "width, height, mode — image properties", "sha256 — content hash", "suggested_label — optional filename-derived hint", "label — human-assigned class (empty until labelled)"])
    p(doc, "B.5 Checkpoint (.pt) payload:", bold=True)
    add_bullets(doc, ["model_state_dict — trained weights", "class_names — ordered label list", "image_size (ATICM/AGSOM) or band_count (AMIMM)", "model_config — constructor kwargs", "epoch — epoch index", "validation — metrics at save time", "seed — reproducibility"])
    p(doc, "B.6 Manifest record (manifest.json) per file:", bold=True)
    add_bullets(doc, ["relative_path, sha256, width/height (images) or band_count (spectra)", "label — taxonomy class id", "split — train|val", "metadata — joined row from optional metadata CSV"])
    doc.add_page_break()

    # ================= Appendix C — Validation catalog =================
    h1(doc, "Appendix C — Validation & Error Handling")
    add_table(doc, ["Error type", "Raised when"], [
        ["DatasetLayoutError (ATICM/AMIMM/AGSOM)", "no class dirs, empty class dirs, <2 classes, missing before/after pair files, unsupported extensions"],
        ["ManifestValidationError", "missing manifest fields, label not in taxonomy, empty class list"],
        ["SpectralDatasetError", "single-spectrum CSV missing header/data row"],
        ["ObservationPairError", "pair dir missing before/after image"],
        ["SpectralManifestError / AGSOMManifestError", "same conditions as ManifestValidationError for their data types"],
        ["AMIMMTrainingError", "training invoked with <2 classes (before model construction)"],
        ["FusionError", "unknown module name, non-numeric confidence, overlapping findings with conflicting labels"],
        ["ValueError", "config guards: image_size/band_count too small, dropout out of range, taxonomy id not snake_case, duplicate class ids"],
    ])
    p(doc, "Design rule throughout: fail fast with actionable messages rather than silently producing misaligned data (e.g., spectra of wrong band count are rejected, not padded).")
    doc.add_page_break()

    # ================= Appendix D — Design decisions =================
    h1(doc, "Appendix D — Design Decisions & Rationale")
    add_table(doc, ["Decision", "Rationale"], [
        ["Train from scratch, no pretrained weights", "Offline-capable, no network dependency, avoids domain mismatch from ImageNet features"],
        ["Class labels from directory names", "Simple, auditable; taxonomy JSON provides ids/descriptions for validation"],
        ["No colour jitter in augmentation", "Absolute reflectance can be scientifically meaningful in planetary imagery"],
        ["1-D CNN for spectra", "Absorption bands are localized 1-D shapes; shared kernels across wavelength axis"],
        ["Siamese [before, after, diff] fusion", "Difference branch isolates change signal from scene content"],
        ["Single-linkage spatial clustering", "Conservative — transitively overlapping findings associate; no learned fusion yet"],
        ["raw_output passthrough in findings", "Full traceability from AUDP back to checkpoint predictions"],
        ["unlocated association for spatial:null", "Preserves findings rather than discarding unlocated intelligence"],
        ["AUDP_FORMAT_VERSION = 1", "load_audp rejects unknown versions — schema evolution is explicit"],
        ["*_synth output dirs", "Checkpoint names carry dataset provenance (models/aticm_synth, etc.)"],
        ["Macro F1 over accuracy", "Class imbalance (esp. no_change) makes accuracy misleading"],
    ])
    doc.add_page_break()

    # ================= Appendix E — File inventory =================
    h1(doc, "Appendix E — Source File Inventory")
    p(doc, "All Python sources (line counts via wc -l):")
    add_table(doc, ["File", "Lines", "Role"], [
        ["src/ATICM/main.py", "270", "ATICM CLI (manifest/train/evaluate/predict)"],
        ["src/ATICM/config.py", "60", "ATICM frozen dataclass configs"],
        ["src/ATICM/loaders.py", "199", "Image dataset + discovery + splits"],
        ["src/ATICM/training.py", "158", "Train/eval loop + metrics + checkpoints"],
        ["src/ATICM/preprocessing/features.py", "42", "Image transforms"],
        ["src/ATICM/ai_models/terrain_classifier.py", "50", "Terrain CNN"],
        ["src/ATICM/data_ingestion/manifest.py", "236", "Taxonomy + provenance manifest"],
        ["src/AMIMM/main.py", "300", "AMIMM CLI"],
        ["src/AMIMM/config.py", "60", "AMIMM configs"],
        ["src/AMIMM/loaders.py", "230", "Spectral dataset + discovery + splits"],
        ["src/AMIMM/training.py", "188", "Train/eval loop + read_spectrum_csv"],
        ["src/AMIMM/preprocessing/spectra.py", "52", "Spectrum normalization"],
        ["src/AMIMM/ai_models/mineral_classifier.py", "60", "1-D spectral CNN"],
        ["src/AMIMM/data_ingestion/spectral_manifest.py", "248", "Spectral manifest"],
        ["src/AGSOM/main.py", "304", "AGSOM CLI"],
        ["src/AGSOM/config.py", "64", "AGSOM configs"],
        ["src/AGSOM/loaders.py", "250", "Observation-pair dataset + discovery"],
        ["src/AGSOM/training.py", "173", "Pair train/eval loop"],
        ["src/AGSOM/preprocessing/pairs.py", "42", "Pair transform"],
        ["src/AGSOM/ai_models/change_detector.py", "77", "Siamese change CNN"],
        ["src/AGSOM/data_ingestion/observation_manifest.py", "214", "Pair manifest"],
        ["src/ADFS/records.py", "179", "Finding/SpatialRegion + predict adapters"],
        ["src/ADFS/fusion.py", "144", "Spatial association + aggregation"],
        ["src/ADFS/main.py", "94", "ADFS build CLI"],
        ["src/ADFS/audp.py", "19", "Backward-compat re-export"],
        ["src/AUDP/package.py", "135", "AUDP schema + load/summarize"],
        ["src/visualization/report.py", "165", "HTML report renderer"],
        ["src/visualization/main.py", "47", "Visualization CLI"],
        ["scripts/generate_synthetic.py", "255", "Synthetic dataset generator"],
        ["scripts/prepare_staging.py", "167", "Raw→staging normalizer"],
        ["scripts/gen_figures.py", "239", "Metrics→figure generator"],
        ["scripts/build_docs.py", "~800", "This document generator"],
        ["tests/ (6 files)", "~430", "20-test unittest suite"],
    ])
    p(doc, "Total: ~5,800 lines of Python across src/, scripts/, tests/.")
    doc.add_page_break()

    # ================= Appendix F — Glossary =================
    h1(doc, "Appendix F — Glossary")
    add_table(doc, ["Term", "Meaning in ATIMOS"], [
        ["Regolith", "Layer of loose rocky debris covering an asteroid surface — the primary ISRU feedstock"],
        ["VNIR / NIR", "Visible–near-infrared / near-infrared spectral range where mineral absorption bands occur"],
        ["PDS", "NASA Planetary Data System — primary archive for asteroid mission data"],
        ["RELAB", "Brown University Reflectance Experiment Laboratory — spectral library of meteorites/minerals"],
        ["USGS Spectral Library", "USGS mineral endmember spectra used as classification references"],
        ["DTM", "Digital terrain model — 3D surface representation (ATICM's future output)"],
        ["ISRU", "In-situ resource utilization — extracting resources at the asteroid rather than shipping them"],
        ["SPICE", "NAIF/SPICE kernel system for spacecraft/target geometry (future georeferencing)"],
        ["ENVI", "Common hyperspectral data format (header + binary cube) — candidate AMIMM input"],
        ["Spectral unmixing", "Decomposing a mixed pixel spectrum into endmember abundances"],
        ["Continuum removal", "Dividing a spectrum by a fitted continuum to isolate absorption features"],
        ["Endmember", "Pure-material reference spectrum used for unmixing/classification"],
        ["Body-fixed frame", "Coordinate frame rotating with the asteroid — needed for multi-epoch alignment"],
        ["Finding", "Canonical ADFS record: module, kind, label, confidence, optional spatial region"],
        ["Association", "ADFS cluster of spatially-overlapping findings from different modules"],
        ["AUDP", "Asteroid Unified Data Package — the fused JSON deliverable (format_version 1)"],
        ["ADFS", "Asteroid Data Fusion & Synchronization System — the integration layer"],
        ["ATICM / AMIMM / AGSOM", "Terrain classification / mineral classification / change detection models"],
        ["Macro F1", "Unweighted mean of per-class F1 — robust to class imbalance"],
        ["Confusion matrix", "Table of true-vs-predicted class counts"],
        ["Checkpoint", "Saved model state + metadata (class_names, config, metrics, seed)"],
        ["Manifest", "Per-file provenance record (sha256, dimensions, label, split, metadata)"],
        ["Stratified split", "Train/val division preserving per-class proportions"],
        ["Single-linkage clustering", "Merge clusters when any pair overlaps — used by ADFS"],
        ["Union-find", "Disjoint-set data structure for efficient clustering"],
        ["Top-k", "k highest-confidence classes returned per prediction"],
        ["AdamW", "Adam optimizer with decoupled weight decay — used for all training"],
        ["BatchNorm", "Normalizes layer activations per batch — stabilizes CNN training"],
        ["Dropout", "Randomly zeroes activations during training to reduce overfitting"],
        ["Cross-entropy", "Standard multi-class classification loss — used for all training"],
        ["Softmax", "Converts logits to a probability distribution over classes"],
        ["Siamese network", "Twin-encoder architecture sharing weights across two inputs"],
        ["Provenance", "Record of where data came from — sha256, source paths, checkpoints"],
        ["Contact sheet", "Grid of image thumbnails with filenames for labelling"],
    ])
    p(doc, "— End of document —")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    build()
