"""
RadarDataset: PyTorch Dataset for radar image classification.

Loads radar images from directory structure data/{split}/{class_name}/*.png|jpg
with dBZ-aware normalization (clip -30 to 80 dBZ, scale to [0,1]).
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class RadarDataset(Dataset):
    """
    Radar image dataset with dBZ-aware normalization.

    Args:
        root_dir: Path to data directory (e.g., 'data/train')
        classes: Ordered list of class names (default: ['heavy_rain', 'hail', 'normal'])
        transform: Albumentations transform pipeline (default: None for Phase 1)
        dbz_min: Minimum dBZ value to clip (default: -30.0)
        dbz_max: Maximum dBZ value to clip (default: 80.0)
    """

    def __init__(
        self,
        root_dir: str,
        classes: Optional[List[str]] = None,
        transform=None,
        dbz_min: float = -30.0,
        dbz_max: float = 80.0,
    ):
        self.root_dir = root_dir
        self.classes = classes or ["heavy_rain", "hail", "normal"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.dbz_min = dbz_min
        self.dbz_max = dbz_max

        # Scan directory structure to build file list
        self.samples: List[Tuple[str, int]] = []
        for class_name in self.classes:
            class_dir = Path(root_dir) / class_name
            if class_dir.exists():
                for img_path in class_dir.glob("*.png"):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
                for img_path in class_dir.glob("*.jpg"):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # Load image — radar images are single-channel dBZ values
        image = np.array(Image.open(img_path))

        # Ensure single-channel: take first channel if RGB
        if len(image.shape) == 3:
            image = image[:, :, 0]

        # dBZ normalization: clip to [dbz_min, dbz_max] and scale to [0, 1]
        image = np.clip(image, self.dbz_min, self.dbz_max)
        image = ((image - self.dbz_min) / (self.dbz_max - self.dbz_min)).astype(np.float32)

        # Apply augmentation transforms if provided (albumentations expects dict with 'image' key)
        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented["image"]
        else:
            # No transform: convert to PyTorch tensor directly
            image = torch.from_numpy(image).unsqueeze(0)  # Add channel dimension

        return image, label
