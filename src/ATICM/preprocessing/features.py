"""Stable image preprocessing used for asteroid terrain imagery."""

from __future__ import annotations

from torchvision import transforms

# ImageNet statistics are a well-tested neutral baseline for RGB sensor images.
# They can be replaced with mission-specific channel statistics once enough
# calibrated training data is available.
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def build_training_transform(image_size: int) -> transforms.Compose:
    """Return augmentation and normalization for labelled training imagery.

    Horizontal and vertical flips are appropriate for texture/terrain classes
    that have no guaranteed camera orientation. No colour jitter is applied:
    absolute reflectance may later be scientifically meaningful.
    """

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(RGB_MEAN, RGB_STD),
        ]
    )


def build_inference_transform(image_size: int) -> transforms.Compose:
    """Return deterministic preprocessing for validation and inference."""

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(RGB_MEAN, RGB_STD),
        ]
    )
