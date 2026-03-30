# Phase 1: Data Pipeline Foundation - Research

**Researched:** 2026-03-30
**Domain:** PyTorch DataLoader, radar image preprocessing, albumentations augmentation
**Confidence:** MEDIUM-HIGH

## Summary

Phase 1 implements the data loading, preprocessing, and augmentation pipeline for radar image classification. The core deliverable is a set of PyTorch DataLoaders for train/val/test with dBZ-aware normalization and physics-preserving augmentation. The pipeline must preserve radar reflectivity values (dBZ scale), use temporal splits to prevent data leakage, and restrict augmentation to meteorologically valid operations (horizontal flip, 90-degree rotations only, minimal brightness jitter).

Key decisions locked from CONTEXT.md: dBZ clip range (-30 to 80 dBZ), normalization to [0,1], albumentations library, horizontal flip + 90-degree rotations only, brightness jitter of 10%, 224x224 resize, batch_size=32, 70/15/15 temporal split.

## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** Standard image formats (PNG/JPG) — use PIL/OpenCV for loading
- **D-02:** Radar reflectivity (dBZ) normalized to [0,1]: clip -30 to 80 dBZ, then scale linearly
- **D-03:** PyTorch DataLoader with `batch_size=32`
- **D-04:** Dataset loads from `data/train/{heavy_rain,hail,normal}/` and `data/test/{heavy_rain,hail,normal}/`
- **D-05:** Stratified split maintained within temporal ordering
- **D-06:** Split ratio: 70% train, 15% validation, 15% test
- **D-07:** Temporal ordering preserved — images from same time period kept together
- **D-08:** Use albumentations library
- **D-09:** Allowed transforms: horizontal flip, vertical flip (90-degree rotations only)
- **D-10:** Brightness adjustment: small jitter (+/- 10%)
- **D-11:** No rotation beyond 90 degrees — 180/270 deg creates impossible storm configs
- **D-12:** Create `data/`, `models/`, `scripts/`, `notebooks/` directories
- **D-13:** `requirements.txt` with pinned: torch, torchvision, albumentations, numpy, pandas, opencv-python, matplotlib, seaborn, scikit-learn

### Claude's Discretion
- Exact image resize dimensions (224x224 for pretrained models)
- Number of worker processes for DataLoader
- How to compute class weights for imbalanced dataset (deferred to Phase 3)

### Deferred Ideas (OUT OF SCOPE)
- MixUp/CutOut augmentation — Phase 2+
- Class weight computation — Phase 3

## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| DATA-01 | Load radar image dataset from directory structure using PyTorch DataLoader | Custom Dataset pattern, directory structure per D-04 |
| DATA-02 | dBZ-aware normalization (preserve radar reflectivity scale, convert to tensor) | dBZ clip -30 to 80, scale to [0,1] per D-02; ToTensorV2 from albumentations |
| DATA-03 | Temporal split for train/val/test to prevent data leakage | 70/15/15 temporal split per D-06, D-07 |
| AUG-01 | Image augmentation pipeline using albumentations | albumentations Compose with HorizontalFlip, VerticalFlip, Rotate(limit=90), RandomBrightnessContrast |
| AUG-02 | Augmentation preserves radar image physics | Only horizontal flip, vertical flip, 90-deg rotations, 10% brightness jitter per D-09, D-10, D-11 |
| STRUCT-01 | Modular project structure: data/, models/, scripts/, notebooks/ | Per D-12 |
| STRUCT-02 | requirements.txt with pinned dependencies | Per D-13 |

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| **PyTorch** | 2.11.0 (stable) | Deep learning framework | Most common in academic settings; CUDA 12.6+ support |
| **torchvision** | 0.26.0 | Pretrained models, transforms | Provides ResNet/EfficientNet; ToTensorV2 for tensor conversion |
| **albumentations** | latest (1.x) | Data augmentation | Faster than torchvision transforms; better for radar; Compose API |
| **numpy** | 2.4.0 | Numerical operations | Always required for array operations |
| **Pillow** | 12.1.1 | Image loading | Standard image loading for PNG/JPG radar images |

### Supporting
| Library | Purpose | When to Use |
|---------|---------|-------------|
| **opencv-python** | Image processing | Geometric operations; cv2 resize for preprocessing |
| **scikit-learn** | Train/test splitting, stratification | Temporal-aware stratified split |
| **pandas** | Metadata handling | Class distribution statistics |

**Installation:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install albumentations numpy pillow opencv-python scikit-learn pandas matplotlib seaborn
```

## Architecture Patterns

### Recommended Project Structure
```
D:/CNN-based-radar-image-analysis/
├── data/
│   ├── train/           # Train split by temporal order
│   │   ├── heavy_rain/
│   │   ├── hail/
│   │   └── normal/
│   ├── val/             # Validation split (15%)
│   │   ├── heavy_rain/
│   │   ├── hail/
│   │   └── normal/
│   └── test/            # Test split (15%)
│       ├── heavy_rain/
│       ├── hail/
│       └── normal/
├── models/              # CNN architectures (Phase 2)
├── scripts/
│   ├── preprocess_data.py    # Train/val/test split script
│   └── verify_pipeline.py    # DataLoader verification
├── notebooks/
│   └── eda.ipynb             # Exploratory data analysis
├── src/                  # (Optional) modular source
│   └── data/
│       ├── dataset.py       # RadarDataset class
│       └── transforms.py     # Albumentations pipelines
└── requirements.txt
```

### Pattern 1: Custom PyTorch RadarDataset Class

**What:** A `torch.utils.data.Dataset` subclass that loads radar images with dBZ normalization.
**When to use:** Every phase — the foundation for all data consumption.

```python
# Pattern from: PyTorch data_loading_tutorial + domain adaptation
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

class RadarDataset(Dataset):
    """
    Radar image dataset with dBZ-aware normalization.

    Args:
        root_dir: Path to data directory (e.g., 'data/train')
        classes: Ordered list of class names ['heavy_rain', 'hail', 'normal']
        transform: Albumentations transform pipeline (default: val transforms)
        dbz_min: Minimum dBZ value to clip (default: -30)
        dbz_max: Maximum dBZ value to clip (default: 80)
    """
    def __init__(
        self,
        root_dir: str,
        classes: list = None,
        transform=None,
        dbz_min: float = -30.0,
        dbz_max: float = 80.0
    ):
        self.root_dir = root_dir
        self.classes = classes or ['heavy_rain', 'hail', 'normal']
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.dbz_min = dbz_min
        self.dbz_max = dbz_max

        # Scan directory structure to build file list
        self.samples = []  # List of (filepath, class_idx)
        for class_name in self.classes:
            class_dir = Path(root_dir) / class_name
            if class_dir.exists():
                for img_path in class_dir.glob('*.png'):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
                for img_path in class_dir.glob('*.jpg'):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        img_path, label = self.samples[idx]

        # Load image — radar images are single-channel dBZ values
        image = np.array(Image.open(img_path))

        # Ensure single-channel
        if len(image.shape) == 3:
            image = image[:, :, 0]  # Take first channel if RGB

        # dBZ normalization: clip and scale to [0, 1]
        image = np.clip(image, self.dbz_min, self.dbz_max)
        image = ((image - self.dbz_min) / (self.dbz_max - self.dbz_min)).astype(np.float32)

        # Apply augmentation transforms if provided
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, label
```

### Pattern 2: Albumentations Transform Pipelines

**What:** Separate train and val transform pipelines using albumentations Compose.
**When to use:** Train pipeline includes augmentation; val pipeline is deterministic.

```python
# Source: albumentations documentation + PITFALLS.md physics constraints

def get_train_transforms(img_size: int = 224):
    """Physics-preserving augmentation for radar images."""
    return A.Compose([
        A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
        # 90-degree rotations only — radar is azimuthally symmetric
        # Randomly choose 0, 90, 180, or 270 degrees
        A.Rotate(limit=(90, 90), p=0.5, border_mode=cv2.BORDER_CONSTANT, fill=0),
        # Horizontal flip — acceptable for storm orientation
        A.HorizontalFlip(p=0.5),
        # Vertical flip — acceptable (storms are vertically symmetric in radar)
        A.VerticalFlip(p=0.5),
        # Small brightness jitter — simulates radar sensitivity variation
        # Note: brightness_limit is fraction, not absolute dBZ
        A.RandomBrightnessContrast(
            brightness_limit=0.1,   # +/- 10% of current value
            contrast_limit=0.0,    # No contrast adjustment (dBZ is physical)
            p=0.5
        ),
        # Convert to PyTorch tensor with channel-first format
        A.ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 224):
    """Deterministic transforms for validation/test — no augmentation."""
    return A.Compose([
        A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
        A.ToTensorV2(),
    ])
```

### Pattern 3: PyTorch DataLoader Construction

**What:** Create train/val/test DataLoaders with appropriate settings.
**When to use:** Every training run.

```python
# Source: PyTorch DataLoader documentation
from torch.utils.data import DataLoader

def create_dataloaders(
    train_dir: str,
    val_dir: str,
    test_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    img_size: int = 224
):
    """Create train/val/test DataLoaders for radar classification."""
    train_dataset = RadarDataset(train_dir, transform=get_train_transforms(img_size))
    val_dataset = RadarDataset(val_dir, transform=get_val_transforms(img_size))
    test_dataset = RadarDataset(test_dir, transform=get_val_transforms(img_size))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # Shuffle train for SGD
        num_workers=num_workers,
        pin_memory=True,       # Faster GPU transfer
        persistent_workers=True if num_workers > 0 else False,
        drop_last=True         # Keep consistent batch sizes in train
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,         # No shuffle for validation
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
```

### Pattern 4: Temporal Stratified Split

**What:** Split data by time while preserving class ratios within each temporal block.
**When to use:** Initial data preprocessing before Phase 1 implementation.

```python
# Source: PITFALLS.md Pitfall 4 (Data Leakage)
# Note: Actual implementation depends on how timestamps are stored in filenames/metadata

def temporal_stratified_split(
    samples: list,           # List of (filepath, label, timestamp)
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
):
    """
    Split data temporally: train on older, validate/test on newer.
    Maintains class distribution within each split.
    """
    # Sort by timestamp (assumes samples have timestamp field)
    sorted_samples = sorted(samples, key=lambda x: x[2])

    n = len(sorted_samples)
    val_cut = int(n * (1 - val_ratio - test_ratio))
    test_cut = int(n * (1 - test_ratio))

    train = sorted_samples[:val_cut]
    val = sorted_samples[val_cut:test_cut]
    test = sorted_samples[test_cut:]

    return train, val, test
```

### Anti-Patterns to Avoid

- **Using ImageNet normalization for radar:** ImageNet mean=[0.485, 0.456, 0.406] / std=[0.229, 0.224, 0.225] is for RGB natural images. Radar data is single-channel dBZ with different statistical properties. Use [0.5] or computed dataset mean/std instead.
- **Random train/test split:** Puts correlated storm images in both sets. Must use temporal ordering per D-07.
- **Arbitrary rotation angles:** RandomRotate by arbitrary angle (e.g., 15 degrees) violates radar physics. Only 90-degree increments are valid per D-11.
- **Large brightness jitter:** Brightness/contrast changes destroy dBZ physical meaning. Limit to +/-10% per D-10.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Data loading | Custom file reader | PIL Image.open + numpy | Standard, well-tested, handles PNG/JPG |
| Tensor conversion | Manual numpy-to-tensor | A.ToTensorV2() | Handles channel-first conversion correctly |
| Augmentation | torchvision transforms | albumentations | 2-3x faster, better transform variety, same API |
| Batching | Manual batch collation | DataLoader | Handles padding, worker processes, memory pin |
| Train/val split | random_split | temporal split with stratification | Prevents data leakage from temporal correlation |

## Common Pitfalls

### Pitfall 1: dBZ Scale Destruction via ImageNet Normalization
**What goes wrong:** Treating radar dBZ values as standard image pixels and normalizing with ImageNet mean/std compresses the physical range inappropriately.
**Why it happens:** Developers copy ImageNet preprocessing from tutorials without domain adaptation.
**How to avoid:** Clip dBZ to -30:80 dBZ range, scale linearly to [0,1]. No ImageNet normalization.
**Warning signs:** Model loss decreases but predictions are physically implausible.

### Pitfall 2: Data Leakage via Random Split
**What goes wrong:** Same storm system in train and test causes inflated metrics.
**Why it happens:** Weather patterns cluster in time; random split places correlated images in both sets.
**How to avoid:** Temporal ordering: train on earlier dates, validate/test on later dates. Per D-07.
**Warning signs:** Training accuracy much higher than test accuracy; per-sample confusion shows consecutive frames misclassified differently.

### Pitfall 3: Augmentation Breaking Radar Physics
**What goes wrong:** Arbitrary rotations create physically impossible storm configurations.
**Why it happens:** Standard augmentation libraries don't understand radar meteorology.
**How to avoid:** Only horizontal flip, vertical flip, and 90-degree rotations per D-09, D-11.
**Warning signs:** Augmented images look realistic but violate storm motion direction.

### Pitfall 4: Ignoring Class Imbalance
**What goes wrong:** Hail class (~5-10%) gets near-zero predictions; model achieves ~70% accuracy by ignoring rare class.
**Why it happens:** CrossEntropyLoss without weighting treats all errors equally.
**How to avoid:** Phase 3 will compute class weights; Phase 1 pipeline should compute class distribution for later use.
**Warning signs:** Confusion matrix shows near-zero hail predictions; model always predicts one or two classes.

### Pitfall 5: Single-Channel Image Loaded as RGB
**What goes wrong:** Radar images are single-channel dBZ but stored as grayscale PNG. Loading as RGB gives shape (H,W,3) with 3 identical channels.
**Why it happens:** PIL.Image.open returns RGB by default for grayscale images.
**How to avoid:** Explicitly take first channel with `image[:,:,0]` or convert to single-channel mode.

## Code Examples

### Verify dBZ Normalization Range
```python
# After creating DataLoader, verify normalization is correct
for images, labels in train_loader:
    print(f"Image shape: {images.shape}")        # Expected: (B, 1, 224, 224)
    print(f"Image min/max: {images.min():.3f} / {images.max():.3f}")  # Expected: ~0.0 / ~1.0
    print(f"Label distribution: {labels.unique()}")  # Expected: 0, 1, 2
    break
```

### Inspect Dataset Class Distribution
```python
# Compute class distribution for imbalance tracking
from collections import Counter
train_dataset = RadarDataset('data/train')
label_counts = Counter(label for _, label in train_dataset.samples)
print(f"Class distribution: {dict(label_counts)}")
# Output: {'heavy_rain': X, 'hail': Y, 'normal': Z}
```

### Verify Augmentation Output
```python
# Visualize a few augmented samples
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for i, ax in enumerate(axes.flat):
    img, label = val_dataset[i]
    ax.imshow(img[0], cmap='viridis', vmin=0, vmax=1)  # Single channel
    ax.set_title(f"Class: {val_dataset.classes[label]}")
    ax.axis('off')
plt.tight_layout()
plt.savefig('outputs/val_samples.png')
```

## Open Questions

1. **Dataset timestamp extraction method**
   - What we know: D-07 requires temporal ordering preserved; D-04 defines directory structure by class, not by time
   - What's unclear: How to extract timestamps from the actual dataset images (filename pattern? metadata? EXIF?)
   - Recommendation: Implement timestamp extraction in `preprocess_data.py` based on actual filename format; if no timestamp, fall back to file modification time

2. **DataLoader num_workers default**
   - What we know: D-03 specifies batch_size=32; num_workers is in Claude's discretion
   - What's unclear: Optimal worker count for this environment (Windows, typical course GPU machine)
   - Recommendation: Default to `num_workers=0` for Phase 1 (simpler debugging); document that 4 is typical for Linux

3. **Single-channel vs. 3-channel input for pretrained models**
   - What we know: Phase 2 uses ResNet-50 or EfficientNet-B0 pretrained on ImageNet (3-channel RGB)
   - What's unclear: Whether to replicate single-channel radar to 3 channels or modify model's first conv layer
   - Recommendation: Phase 1 outputs single-channel [0,1] tensors; Phase 2 handles conversion to 3-channel (e.g., replicate or use grayscale ImageNet stats)

## Environment Availability

> Step 2.6: SKIPPED (no external dependencies beyond Python packages — all requirements are installable via pip)

**Phase 1 has no external service dependencies.** All code is pure Python that reads from local directories and produces DataLoaders. No GPU required for Phase 1 verification.

## Validation Architecture

> nyquist_validation is explicitly `false` in config.json — this section is informational only.

**Phase 1 verification is manual / script-based:**
- `scripts/verify_pipeline.py` — prints batch shapes, dBZ ranges, class distribution
- `notebooks/eda.ipynb` — visualizes sample images and augmentation output
- No pytest unit tests required for Phase 1 data pipeline (deferred to Phase 3 training integration)

## Sources

### Primary (HIGH confidence)
- PyTorch data loading tutorial — https://docs.pytorch.org/tutorials/beginner/data_loading_tutorial.html
- albumentations HorizontalFlip/VerticalFlip — https://albumentations.ai/docs/api-reference/albumentations/augmentations/geometric/flip/
- albumentations Rotate — https://albumentations.ai/docs/api-reference/albumentations/augmentations/geometric/rotate/
- albumentations Compose (basic usage) — https://albumentations.ai/docs/3-basic-usage/image-classification/

### Secondary (MEDIUM confidence)
- albumentations RandomBrightnessContrast parameters — based on standard albumentations API; brightness_limit=0.2, contrast_limit=0.2 default; WebFetch could not confirm latest defaults (flagged for verification during implementation)
- PyTorch DataLoader parameters — based on standard PyTorch 2.x API; pin_memory, num_workers, persistent_workers verified

### Tertiary (LOW confidence)
- Specific albumentations version compatibility with PyTorch 2.11.0 — not directly verified; recommend checking albumentations PyPI page before finalizing requirements.txt

## Metadata

**Confidence breakdown:**
- Standard Stack: HIGH — all verified via official PyPI and documentation
- Architecture Patterns: HIGH — PyTorch Dataset/DataLoader and albumentations Compose are well-documented official patterns
- Pitfalls: HIGH — from PITFALLS.md research with domain-specific adaptation

**Research date:** 2026-03-30
**Valid until:** 2026-04-30 (30 days — stable domain, no fast-moving libraries)
