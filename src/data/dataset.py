"""
CloudDataset: PyTorch Dataset for cloud weather image classification.

Loads cloud images from directory structure data/{split}/{class_name}/*.png|jpg
with ImageNet normalization (standard for pretrained CNN models).
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class CloudDataset(Dataset):
    """
    Cloud weather image dataset with ImageNet normalization.

    Args:
        root_dir: Path to data directory (e.g., 'data/train')
        classes: Ordered list of class names (default: 4 weather classes)
        transform: Albumentations transform pipeline (default: None)
    """

    def __init__(
        self,
        root_dir: str,
        classes: Optional[List[str]] = None,
        transform=None,
    ):
        self.root_dir = root_dir
        self.classes = classes or ["Cloudy", "Rain", "Shine", "Sunrise"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform

        # Scan directory structure to build file list
        self.samples: List[Tuple[str, int]] = []
        for class_name in self.classes:
            class_dir = Path(root_dir) / class_name
            if class_dir.exists():
                for img_path in class_dir.glob("*.png"):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
                for img_path in class_dir.glob("*.jpg"):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
                for img_path in class_dir.glob("*.jpeg"):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
                for img_path in class_dir.glob("*.JPEG"):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
                for img_path in class_dir.glob("*.JPG"):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # Load RGB image
        image = np.array(Image.open(img_path).convert("RGB"))

        # Apply augmentation transforms if provided
        if self.transform is not None:
            augmented = self.transform(image=image)
            # ToTensorV2() gives uint8 tensor [0, 255], need to convert and normalize
            image = augmented["image"].clone().float().div_(255.0)  # CHW, [0, 1]
            # Apply ImageNet normalization
            for t, m, s in zip(image, IMAGENET_MEAN, IMAGENET_STD):
                t.sub_(m).div_(s)
        else:
            # No transform: convert to tensor and normalize
            image = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)  # HWC -> CHW, [0, 1]
            for t, m, s in zip(image, IMAGENET_MEAN, IMAGENET_STD):
                t.sub_(m).div_(s)

        return image, label


# Keep RadarDataset as alias for backwards compatibility
RadarDataset = CloudDataset
