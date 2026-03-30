"""
Albumentations transform pipelines for radar image augmentation.

Physics-preserving augmentation per D-08, D-09, D-10, D-11 from phase context:
- Horizontal flip: preserves storm orientation
- Vertical flip: preserves storm orientation
- 90-degree rotations only: 180/270 create physically impossible storm configs
- Brightness jitter +/-10%: simulates radar sensitivity variations
- No contrast adjustment: dBZ is a physical measurement, not image aesthetics
"""

import albumentations as A
import cv2


def get_train_transforms(img_size: int = 224) -> A.Compose:
    """
    Physics-preserving augmentation pipeline for training.

    Applies:
    - Resize to img_size x img_size
    - Random 90-degree rotation (p=0.5)
    - Horizontal flip (p=0.5)
    - Vertical flip (p=0.5)
    - Brightness contrast adjustment (brightness only, +/-10%)

    Args:
        img_size: Target image size (default: 224 for pretrained models)

    Returns:
        A.Compose transform pipeline
    """
    return A.Compose([
        A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
        A.Rotate(
            limit=(90, 90),
            p=0.5,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.1,
            contrast_limit=0.0,
            p=0.5
        ),
        A.ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 224) -> A.Compose:
    """
    Deterministic transform pipeline for validation.

    Validation transforms are deterministic (no augmentation) to ensure
    consistent evaluation across epochs.

    Applies:
    - Resize to img_size x img_size
    - Convert to tensor

    Args:
        img_size: Target image size (default: 224 for pretrained models)

    Returns:
        A.Compose transform pipeline
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.ToTensorV2(),
    ])


def get_test_transforms(img_size: int = 224) -> A.Compose:
    """
    Transform pipeline for test set.

    Same as validation transforms (no augmentation) to ensure
    consistent evaluation.

    Args:
        img_size: Target image size (default: 224 for pretrained models)

    Returns:
        A.Compose transform pipeline
    """
    return get_val_transforms(img_size)
