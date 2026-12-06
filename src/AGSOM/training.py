"""Training, validation, checkpointing, and prediction helpers for AGSOM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import nn

from .config import ModelConfig


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    accuracy: float
    samples: int


def classification_report(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    class_names: tuple[str, ...],
    device: torch.device,
) -> dict:
    """Return class-aware, JSON-serializable metrics for observation pairs."""

    if len(class_names) < 2:
        raise ValueError("classification_report requires at least two class names.")
    model.eval()
    class_count = len(class_names)
    confusion = torch.zeros((class_count, class_count), dtype=torch.int64)
    with torch.inference_mode():
        for before, after, labels in batches:
            logits = model(before.to(device), after.to(device))
            predictions = logits.argmax(dim=1).cpu()
            labels = labels.cpu()
            if torch.any(labels < 0) or torch.any(labels >= class_count):
                raise ValueError("Encountered a label outside the class_names range.")
            positions = labels * class_count + predictions
            confusion += torch.bincount(positions, minlength=class_count**2).reshape(
                class_count, class_count
            )

    total = int(confusion.sum().item())
    if total == 0:
        raise RuntimeError("No samples were received by the data loader.")
    per_class: dict[str, dict[str, float | int]] = {}
    precision_values: list[float] = []
    recall_values: list[float] = []
    f1_values: list[float] = []
    for index, class_name in enumerate(class_names):
        true_positive = int(confusion[index, index].item())
        false_positive = int(confusion[:, index].sum().item()) - true_positive
        false_negative = int(confusion[index, :].sum().item()) - true_positive
        support = int(confusion[index, :].sum().item())
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
    return {
        "samples": total,
        "accuracy": int(confusion.diag().sum().item()) / total,
        "classes": per_class,
        "macro_average": {
            "precision": sum(precision_values) / class_count,
            "recall": sum(recall_values) / class_count,
            "f1": sum(f1_values) / class_count,
        },
        "confusion_matrix": {
            "rows_are_actual": list(class_names),
            "columns_are_predicted": list(class_names),
            "values": confusion.tolist(),
        },
    }


def resolve_device(requested: str) -> torch.device:
    """Resolve an explicit device or choose CUDA when ``auto`` is requested."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this environment.")
    return device


def run_pair_epoch(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> EpochMetrics:
    """Train once when an optimizer is supplied, otherwise evaluate once.

    Each batch is ``(before, after, label)`` for the Siamese change model.
    """

    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    context = torch.enable_grad() if is_training else torch.inference_mode()
    with context:
        for before, after, labels in batches:
            before = before.to(device, non_blocking=True)
            after = after.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(before, after)
            loss = criterion(logits, labels)
            if is_training:
                loss.backward()
                optimizer.step()
            count = labels.size(0)
            total_loss += loss.item() * count
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += count
    if total_samples == 0:
        raise RuntimeError("No samples were received by the data loader.")
    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
        samples=total_samples,
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    class_names: tuple[str, ...],
    model_config: ModelConfig,
    image_size: int,
    epoch: int,
    validation: EpochMetrics,
) -> None:
    """Save all information required to reproduce an inference prediction."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "epoch": epoch,
            "class_names": class_names,
            "image_size": image_size,
            "model_config": asdict(model_config),
            "model_state": model.state_dict(),
            "validation": asdict(validation),
        },
        path,
    )
