"""Command-line entry point for training and using the AGSOM change model."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from .ai_models import ChangeDetector
from .config import DataConfig, ModelConfig, TrainingConfig
from .data_ingestion import (
    build_observation_manifest,
    load_change_taxonomy,
    write_observation_manifest,
)
from .loaders import build_dataloaders, discover_dataset
from .preprocessing import build_pair_transform
from .training import (
    classification_report,
    resolve_device,
    run_pair_epoch,
    save_checkpoint,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Supports PyTorch releases before weights_only existed.
        return torch.load(path, map_location=device)


def _checkpoint_model(path: Path, device: torch.device) -> tuple[dict, ChangeDetector]:
    checkpoint = _checkpoint(path, device)
    class_names = tuple(checkpoint["class_names"])
    model = ChangeDetector(
        len(class_names), ModelConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return checkpoint, model


def _load_image_tensor(path: Path, transform, device: torch.device) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB")
    return transform(image).unsqueeze(0).to(device)


def train(arguments: argparse.Namespace) -> None:
    data_config = DataConfig(
        root=arguments.data_dir,
        image_size=arguments.image_size,
        batch_size=arguments.batch_size,
        validation_fraction=arguments.validation_fraction,
        num_workers=arguments.num_workers,
        seed=arguments.seed,
    )
    model_config = ModelConfig(
        base_channels=arguments.base_channels,
        dropout=arguments.dropout,
    )
    training_config = TrainingConfig(
        epochs=arguments.epochs,
        learning_rate=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
        device=arguments.device,
    )
    model_config.validate()
    training_config.validate()
    _set_seed(data_config.seed)

    bundle = discover_dataset(data_config)
    loaders = build_dataloaders(bundle, data_config)
    device = resolve_device(training_config.device)
    model = ChangeDetector(len(bundle.class_names), model_config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )

    output_directory = arguments.output_dir
    output_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_directory / "best.pt"
    history: list[dict] = []
    best_accuracy = -1.0
    for epoch in range(1, training_config.epochs + 1):
        train_metrics = run_pair_epoch(model, loaders.train, criterion, device, optimizer)
        validation_metrics = run_pair_epoch(model, loaders.validation, criterion, device)
        record = {
            "epoch": epoch,
            "train": asdict(train_metrics),
            "validation": asdict(validation_metrics),
        }
        history.append(record)
        print(
            f"epoch {epoch:03d}/{training_config.epochs} "
            f"train_loss={train_metrics.loss:.4f} train_acc={train_metrics.accuracy:.3f} "
            f"val_loss={validation_metrics.loss:.4f} val_acc={validation_metrics.accuracy:.3f}"
        )
        if validation_metrics.accuracy > best_accuracy:
            best_accuracy = validation_metrics.accuracy
            save_checkpoint(
                checkpoint_path,
                model,
                bundle.class_names,
                model_config,
                data_config.image_size,
                epoch,
                validation_metrics,
            )

    run_summary = {
        "classes": bundle.class_names,
        "device": str(device),
        "data_config": {**asdict(data_config), "root": str(data_config.root)},
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "history": history,
        "best_checkpoint": str(checkpoint_path),
    }
    best_checkpoint, best_model = _checkpoint_model(checkpoint_path, device)
    run_summary["evaluation"] = classification_report(
        best_model,
        loaders.validation,
        tuple(best_checkpoint["class_names"]),
        device,
    )
    (output_directory / "metrics.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    (output_directory / "evaluation.json").write_text(
        json.dumps(run_summary["evaluation"], indent=2), encoding="utf-8"
    )
    print(f"Saved best checkpoint to {checkpoint_path}")


def manifest(arguments: argparse.Namespace) -> None:
    taxonomy = load_change_taxonomy(arguments.taxonomy)
    dataset_manifest = build_observation_manifest(arguments.data_dir, taxonomy)
    write_observation_manifest(dataset_manifest, arguments.output)
    print(
        f"Wrote {dataset_manifest['record_count']} dataset records to {arguments.output} "
        f"using taxonomy {taxonomy.version}."
    )


def evaluate(arguments: argparse.Namespace) -> None:
    device = resolve_device(arguments.device)
    checkpoint, model = _checkpoint_model(arguments.checkpoint, device)
    class_names = tuple(checkpoint["class_names"])
    data_config = DataConfig(
        root=arguments.data_dir,
        image_size=int(checkpoint["image_size"]),
        batch_size=arguments.batch_size,
        validation_fraction=arguments.validation_fraction,
        num_workers=arguments.num_workers,
        seed=arguments.seed,
    )
    bundle = discover_dataset(data_config)
    if bundle.class_names != class_names:
        raise ValueError(
            "Dataset class order does not match the checkpoint. "
            f"Expected {class_names}; found {bundle.class_names}."
        )
    report = classification_report(
        model,
        build_dataloaders(bundle, data_config).validation,
        class_names,
        device,
    )
    output = arguments.output or arguments.checkpoint.parent / "evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved evaluation report to {output}")


def predict(arguments: argparse.Namespace) -> None:
    if arguments.top_k < 1:
        raise ValueError("top_k must be positive.")
    device = resolve_device(arguments.device)
    checkpoint, model = _checkpoint_model(arguments.checkpoint, device)
    class_names = tuple(checkpoint["class_names"])
    transform = build_pair_transform(int(checkpoint["image_size"]))

    before = _load_image_tensor(arguments.before, transform, device)
    after = _load_image_tensor(arguments.after, transform, device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(before, after), dim=1)[0].cpu()
    ranked_indices = probabilities.argsort(descending=True)[: arguments.top_k].tolist()
    result = {
        "before": str(arguments.before),
        "after": str(arguments.after),
        "checkpoint": str(arguments.checkpoint),
        "predictions": [
            {
                "class": class_names[index],
                "confidence": round(float(probabilities[index]), 6),
            }
            for index in ranked_indices
        ],
    }
    print(json.dumps(result, indent=2))
    if arguments.finding_output is not None:
        from ADFS import findings_from_predictions, write_findings

        findings = findings_from_predictions(
            module="agsom",
            kind="change_event",
            predictions=result["predictions"],
            id_seed=f"{arguments.before}:{arguments.after}:{arguments.checkpoint}",
            source_ref=str(arguments.checkpoint),
            raw_output=result,
        )
        write_findings(findings, arguments.finding_output)
        print(f"Wrote {len(findings)} ADFS findings to {arguments.finding_output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or run the AGSOM surface change-detection model."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingestion = commands.add_parser("manifest", help="Create an observation-pair manifest.")
    ingestion.add_argument("--data-dir", type=Path, required=True)
    ingestion.add_argument(
        "--taxonomy", type=Path, default=Path("configs/change_events.json")
    )
    ingestion.add_argument(
        "--output", type=Path, default=Path("data/interim/observation_manifest.json")
    )
    ingestion.set_defaults(handler=manifest)

    training = commands.add_parser("train", help="Train on labelled observation pairs.")
    training.add_argument("--data-dir", type=Path, required=True)
    training.add_argument("--taxonomy", type=Path, default=Path("configs/change_events.json"))
    training.add_argument("--output-dir", type=Path, default=Path("models/agsom"))
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch-size", type=int, default=16)
    training.add_argument("--image-size", type=int, default=224)
    training.add_argument("--validation-fraction", type=float, default=0.2)
    training.add_argument("--base-channels", type=int, default=32)
    training.add_argument("--dropout", type=float, default=0.25)
    training.add_argument("--learning-rate", type=float, default=1e-3)
    training.add_argument("--weight-decay", type=float, default=1e-4)
    training.add_argument("--device", default="auto")
    training.add_argument("--num-workers", type=int, default=0)
    training.add_argument("--seed", type=int, default=42)
    training.set_defaults(handler=train)

    evaluation = commands.add_parser("evaluate", help="Create class-aware metrics.")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--data-dir", type=Path, required=True)
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--batch-size", type=int, default=16)
    evaluation.add_argument("--validation-fraction", type=float, default=0.2)
    evaluation.add_argument("--device", default="auto")
    evaluation.add_argument("--num-workers", type=int, default=0)
    evaluation.add_argument("--seed", type=int, default=42)
    evaluation.set_defaults(handler=evaluate)

    inference = commands.add_parser(
        "predict", help="Compare an observation pair and report change."
    )
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--before", type=Path, required=True)
    inference.add_argument("--after", type=Path, required=True)
    inference.add_argument("--top-k", type=int, default=3)
    inference.add_argument("--device", default="auto")
    inference.add_argument(
        "--finding-output",
        type=Path,
        help="Optional path to write ADFS finding JSON for this prediction.",
    )
    inference.set_defaults(handler=predict)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
