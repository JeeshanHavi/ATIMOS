"""Generate figures embedded in the ATIMOS project documentation.

Reads model metrics/evaluation JSON and sample synthetic data, writes PNGs
to ``docs/figures/``.

Run from the repository root::

    python scripts/gen_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT_ROOT / "docs" / "figures"
PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS = PROJECT_ROOT / "models"

MODELS_INFO = [
    ("aticm_synth", "ATICM — Terrain Classification"),
    ("amimm_synth", "AMIMM — Mineral Classification"),
    ("agsom_synth", "AGSOM — Change Detection"),
]


def _load(name: str) -> tuple[dict, dict]:
    metrics = json.loads((MODELS / name / "metrics.json").read_text())
    evaluation = json.loads((MODELS / name / "evaluation.json").read_text())
    return metrics, evaluation


def fig_training_curves() -> None:
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    for row, (name, title) in enumerate(MODELS_INFO):
        metrics, _ = _load(name)
        history = metrics["history"]
        epochs = [r["epoch"] for r in history]
        train_loss = [r["train"]["loss"] for r in history]
        val_loss = [r["validation"]["loss"] for r in history]
        train_acc = [r["train"]["accuracy"] for r in history]
        val_acc = [r["validation"]["accuracy"] for r in history]

        ax = axes[row, 0]
        ax.plot(epochs, train_loss, "o-", label="train")
        ax.plot(epochs, val_loss, "s--", label="val")
        ax.set_title(f"{title} — loss")
        ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        ax = axes[row, 1]
        ax.plot(epochs, train_acc, "o-", label="train")
        ax.plot(epochs, val_acc, "s--", label="val")
        ax.set_title(f"{title} — accuracy")
        ax.set_xlabel("epoch"); ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("Training curves — synthetic datasets (CPU, torch 2.15)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIGURES / "training_curves.png", dpi=150)
    plt.close(fig)


def fig_confusion_matrices() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (name, title) in zip(axes, MODELS_INFO):
        _, evaluation = _load(name)
        matrix = np.array(evaluation["confusion_matrix"]["values"])
        labels = evaluation["confusion_matrix"]["rows_are_actual"]
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_xlabel("predicted"); ax.set_ylabel("actual")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Validation confusion matrices", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def fig_terrain_gallery() -> None:
    classes = ["boulder", "crater", "fracture", "ridge", "smooth_regolith"]
    fig, axes = plt.subplots(len(classes), 4, figsize=(8, 10))
    for row, label in enumerate(classes):
        files = sorted((PROCESSED / "terrain_synth" / "train" / label).glob("*.png"))[:4]
        for col, path in enumerate(files):
            axes[row, col].imshow(Image.open(path))
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel(label, fontsize=9)
    fig.suptitle("Synthetic ATICM training samples by class", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIGURES / "terrain_gallery.png", dpi=150)
    plt.close(fig)


def fig_spectra_gallery() -> None:
    import csv

    classes = ["carbonate", "hydrated_phyllosilicate", "metal_opx", "olivine", "plagioclase", "pyroxene"]
    wavelengths = np.linspace(0.4, 4.0, 200)
    fig, ax = plt.subplots(figsize=(9, 5))
    for label in classes:
        directory = PROCESSED / "spectral_synth" / "train" / label
        spectra = []
        for path in sorted(directory.glob("*.csv"))[:30]:
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            spectra.append([float(v) for v in rows[1]])
        spectra = np.array(spectra)
        ax.plot(wavelengths, spectra.mean(axis=0), label=label, linewidth=1.4)
        ax.fill_between(
            wavelengths,
            spectra.mean(axis=0) - spectra.std(axis=0),
            spectra.mean(axis=0) + spectra.std(axis=0),
            alpha=0.15,
        )
    ax.set_xlabel("wavelength (µm)"); ax.set_ylabel("reflectance")
    ax.set_title("Synthetic AMIMM spectra — mean ± 1 std per mineral class")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "spectra_gallery.png", dpi=150)
    plt.close(fig)


def fig_pairs_gallery() -> None:
    classes = ["anomalous_change", "dust_migration", "exposure_change", "mass_movement", "micro_impact", "no_change"]
    fig, axes = plt.subplots(len(classes), 2, figsize=(6, 11))
    for row, label in enumerate(classes):
        pair = PROCESSED / "observations_synth" / "train" / label / "pair_000"
        before = Image.open(pair / "before.png")
        after = Image.open(pair / "after.png")
        axes[row, 0].imshow(before); axes[row, 0].axis("off")
        axes[row, 1].imshow(after); axes[row, 1].axis("off")
        axes[row, 0].set_ylabel(label, fontsize=8)
        if row == 0:
            axes[row, 0].set_title("before", fontsize=9)
            axes[row, 1].set_title("after", fontsize=9)
    fig.suptitle("Synthetic AGSOM observation pairs (one example per class)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIGURES / "pairs_gallery.png", dpi=150)
    plt.close(fig)


def fig_prediction_confidence() -> None:
    findings_dir = PROJECT_ROOT / "findings"
    groups = [
        ("ATICM (boulder image)", findings_dir / "aticm_boulder.json"),
        ("AMIMM (pyroxene spectrum)", findings_dir / "amimm_pyroxene.json"),
        ("AGSOM (micro_impact pair)", findings_dir / "agsom_impact.json"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (title, path) in zip(axes, groups):
        payload = json.loads(path.read_text())
        predictions = payload["findings"][:3]
        labels = [f["label"] for f in predictions]
        confs = [f["confidence"] for f in predictions]
        colors = ["#3a6fd8", "#7d9bd6", "#b9c8e8"]
        ax.bar(range(len(labels)), confs, color=colors)
        ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_ylabel("confidence")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
        for i, v in enumerate(confs):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    fig.suptitle("Top-3 prediction confidencies on held-out synthetic samples", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES / "prediction_confidence.png", dpi=150)
    plt.close(fig)


def fig_equations() -> None:
    """Render the key model equations as images via mathtext."""
    equations = {
        "eq_conv": r"y_{i,j} = \sum_{m}\sum_{n} x_{i+m,\,j+n}\; w_{m,n} + b",
        "eq_softmax": r"p_k = \frac{e^{z_k}}{\sum_{j=1}^{C} e^{z_j}}",
        "eq_ce": r"\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\log p_{y_i}(x_i)",
        "eq_adamw": r"\theta_t = \theta_{t-1} - \eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon} + \lambda\theta_{t-1}\right)",
        "eq_norm": r"\hat{x} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}",
        "eq_overlap": r"d(c_1, c_2) \leq r_1 + r_2",
    }
    for name, tex in equations.items():
        fig = plt.figure(figsize=(6.5, 0.9))
        fig.text(0.5, 0.5, f"${tex}$", ha="center", va="center", fontsize=15)
        fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def fig_audp_overview() -> None:
    """Simple AUDP structure diagram."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axis("off")
    boxes = [
        (0.5, 0.93, "ASTEROID OBSERVATION DATA", "#dbe7f7"),
        (0.5, 0.80, "DATA INGESTION & PREPROCESSING", "#dbe7f7"),
        (0.5, 0.66, "ATICM / AMIMM / AGSOM\n(terrain · spectral · temporal)", "#f3e6c8"),
        (0.5, 0.50, "ADFS — Fusion & Association", "#e2d4f0"),
        (0.5, 0.34, "UNIFIED ASTEROID DATA PACKAGE (AUDP)", "#d8ecd4"),
        (0.5, 0.17, "VISUALIZATION · ANALYSIS · DATA EXPORT", "#dbe7f7"),
    ]
    for x, y, text, color in boxes:
        ax.text(x, y, text, ha="center", va="center", fontsize=10, weight="bold",
                bbox=dict(boxstyle="round,pad=0.5", facecolor=color, edgecolor="#666"))
    for y0, y1 in [(0.88, 0.86), (0.74, 0.72), (0.60, 0.58), (0.44, 0.42), (0.28, 0.26)]:
        ax.annotate("", xy=(0.5, y1), xytext=(0.5, y0),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.5))
    ax.set_title("ATIMOS pipeline — implemented end-to-end on synthetic data", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "pipeline.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_training_curves()
    fig_confusion_matrices()
    fig_terrain_gallery()
    fig_spectra_gallery()
    fig_pairs_gallery()
    fig_prediction_confidence()
    fig_equations()
    fig_audp_overview()
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
