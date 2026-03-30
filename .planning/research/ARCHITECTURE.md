# Architecture Research

**Domain:** CNN-based Radar Image Classification for Extreme Weather Detection
**Researched:** 2026-03-30
**Confidence:** MEDIUM

Note: WebSearch was unavailable during research. Findings are based on established CNN image classification architecture patterns applied to radar imagery domain. Radar-specific patterns verified against meteorological imaging literature where available.

## Standard Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      Data Pipeline Layer                      │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │   Raw Data  │  │  Data       │  │  Data       │         │
│  │   Loader    │→→│  Preprocess │→→│  Augment    │         │
│  └─────────────┘  └─────────────┘  └─────────────┘         │
│                                          │                   │
├──────────────────────────────────────────┼───────────────────┤
│                      Model Layer          │                   │
├──────────────────────────────────────────┼───────────────────┤
│  ┌─────────────────────────────────────────────────────┐    │
│  │              CNN Backbone (Feature Extractor)        │    │
│  │  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐     │    │
│  │  │Conv    │→→│Conv    │→→│Conv    │→→│Conv    │     │    │
│  │  │Block 1 │  │Block 2 │  │Block 3 │  │Block 4 │     │    │
│  │  └────────┘  └────────┘  └────────┘  └────────┘     │    │
│  └─────────────────────────────────────────────────────┘    │
│                           │                                 │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              Classification Head (FC Layers)         │    │
│  │         GlobalPool → FC → Softmax → ClassProbs       │    │
│  └─────────────────────────────────────────────────────┘    │
├─────────────────────────────────────────────────────────────┤
│                      Training Layer                          │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │ Loss     │  │Optimizer │  │ Learning │  │Checkpoint│    │
│  │ Function │  │ (Adam/SGD)│ │ Scheduler│  │ Manager  │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘    │
│       └─────────────┴─────────────┴─────────────┘           │
├─────────────────────────────────────────────────────────────┤
│                    Evaluation Layer                          │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │ Metrics  │  │Confusion │  │Training │  │ Model    │    │
│  │ (Acc/F1) │  │ Matrix   │  │ Curves  │  │ Export   │    │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘    │
└─────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| DataLoader | Load radar images from disk, handle batching | PyTorch DataLoader with custom Dataset class |
| Preprocessor | Normalize pixel values, resize, convert formats | NumPy/OpenCV transforms, radar-specific calibration |
| Augmentor | Apply training-time transforms (flip, rotate, brightness) | Albumentations or torchvision.transforms |
| CNN Backbone | Extract hierarchical features from radar imagery | Custom CNN or transfer learning (ResNet, EfficientNet) |
| Classification Head | Map features to class probabilities | GlobalAveragePooling → FC → Softmax |
| LossFunction | Measure prediction error (CrossEntropy for multiclass) | nn.CrossEntropyLoss |
| Optimizer | Update model weights based on gradients | Adam or SGD with momentum |
| Scheduler | Adjust learning rate during training | StepLR, CosineAnnealingLR |
| CheckpointManager | Save/load model weights and training state | torch.save with epoch/metric tracking |
| MetricsCalculator | Compute evaluation metrics | sklearn.metrics or custom PyTorch implementation |

## Recommended Project Structure

```
CNN-based-radar-image-analysis/
├── data/                      # Dataset management
│   ├── raw/                   # Original unmodified data
│   ├── processed/             # Preprocessed images
│   ├── train/                 # Training split
│   │   ├── heavy_rain/
│   │   ├── hail/
│   │   └── normal/
│   └── test/                  # Test split
│       ├── heavy_rain/
│       ├── hail/
│       └── normal/
├── src/                       # Source code
│   ├── data/                  # Data pipeline
│   │   ├── dataset.py         # PyTorch Dataset class
│   │   ├── transforms.py      # Augmentation pipelines
│   │   └── loader.py          # DataLoader factory
│   ├── models/                # Model definitions
│   │   ├── backbone.py        # CNN architecture
│   │   ├── classifier.py      # Full model wrapper
│   │   └── layers.py          # Custom layers
│   ├── training/              # Training logic
│   │   ├── trainer.py         # Training loop
│   │   ├── optimizer.py       # Optimizer config
│   │   ├── scheduler.py       # LR scheduling
│   │   └── checkpoint.py      # Save/load logic
│   ├── evaluation/            # Evaluation logic
│   │   ├── metrics.py         # Metric calculations
│   │   ├── evaluator.py       # Evaluation loop
│   │   └── visualizer.py      # Plotting functions
│   └── utils/                 # Utilities
│       ├── config.py          # Configuration management
│       └── logging.py         # Logging setup
├── notebooks/                 # Jupyter notebooks for exploration
│   ├── 01_eda.ipynb           # Exploratory data analysis
│   ├── 02_training.ipynb      # Training experiments
│   └── 03_evaluation.ipynb    # Results analysis
├── scripts/                   # Standalone scripts
│   ├── train.py               # Training entry point
│   ├── evaluate.py            # Evaluation entry point
│   └── predict.py             # Inference entry point
├── configs/                   # Configuration files
│   └── default.yaml           # Default hyperparameters
├── outputs/                    # Training outputs
│   ├── checkpoints/           # Model checkpoints
│   ├── logs/                  # Training logs
│   └── figures/               # Generated plots
├── tests/                     # Unit tests
│   ├── test_data.py
│   ├── test_models.py
│   └── test_training.py
├── requirements.txt           # Python dependencies
├── README.md
└── PROJECT.md
```

### Structure Rationale

- **src/data/, src/models/, src/training/, src/evaluation/:** Separates concerns by pipeline stage. Data loading is separate from model architecture, which is separate from training logic.
- **notebooks/:** Exploratory analysis lives separately from production code. Course projects often need rapid iteration on EDA.
- **scripts/:** Standalone executables for common operations (train, evaluate, predict). Allows automation without notebook overhead.
- **outputs/:** All artifacts generated during runs go here, not mixed with source code. Makes cleanup and comparison easy.
- **tests/:** Unit tests for critical components. Catches bugs early, especially valuable during training experiments.
- **configs/:** Hyperparameters in YAML rather than hardcoded. Easier to track what worked.

## Architectural Patterns

### Pattern 1: Transfer Learning from Pretrained CNN

**What:** Use a CNN pretrained on ImageNet (ResNet, VGG, EfficientNet) as the feature extractor, replacing only the final classification layer.

**When to use:** Limited training data, need faster convergence, radar images share general visual features with natural images (edges, textures, gradients).

**Trade-offs:**
- Pros: Faster training, often better generalization, proven architectures
- Cons: May not capture radar-specific features optimally, larger model size

**Example:**
```python
import torchvision.models as models

class RadarClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        # Use ResNet18 pretrained backbone
        self.backbone = models.resnet18(weights='IMAGENET1K_V1')
        # Replace final FC layer for 3-class classification
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)
```

### Pattern 2: Custom Lightweight CNN

**What:** Design a small CNN specifically for radar image classification with fewer parameters.

**When to use:** Need fast inference, limited compute budget, radar images have specific visual patterns (reflectivity values, storm signatures).

**Trade-offs:**
- Pros: Smaller model, faster inference, interpretable architecture
- Cons: May underfit complex patterns, requires more tuning

**Example:**
```python
class LightweightRadarCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
```

### Pattern 3: Data-Centric Training Pipeline

**What:** Separate data preprocessing from model training with explicit data pipelines using PyTorch DataLoader.

**When to use:** Always recommended. Creates reproducible, debuggable data flow.

**Trade-offs:**
- Pros: Clean separation, easy to swap datasets, parallel data loading
- Cons: Slightly more complex initial setup

**Example:**
```python
from torch.utils.data import DataLoader

class RadarDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []  # List of (image_path, label)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image = Image.open(self.samples[idx]['path'])
        label = self.samples[idx]['label']
        if self.transform:
            image = self.transform(image)
        return image, label

# Create data loaders
train_loader = DataLoader(
    RadarDataset(train_dir, transform=train_transforms),
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)
```

## Data Flow

### Training Flow

```
[Disk Raw Images]
       ↓
[DataLoader] → [Preprocess + Augment on batch]
       ↓
[Model (CNN Backbone)] → [Feature Maps]
       ↓
[Global Average Pooling] → [Feature Vector]
       ↓
[FC Classification Head] → [Logits]
       ↓
[Softmax] → [Class Probabilities]
       ↓
[CrossEntropy Loss] → [Loss Value]
       ↓
[Backpropagation] → [Gradient Computation]
       ↓
[Optimizer] → [Weight Update]
       ↓
[Checkpoint (periodic)] → [Saved Model State]
```

### Inference Flow

```
[New Radar Image]
       ↓
[Load Trained Model from Checkpoint]
       ↓
[Preprocess (resize, normalize)]
       ↓
[Model Forward Pass]
       ↓
[Argmax of Softmax Output] → [Predicted Class]
```

### State Management

PyTorch manages state primarily through:

1. **Model state:** `model.state_dict()` - contains all learned parameters
2. **Optimizer state:** `optimizer.state_dict()` - for resuming training
3. **Epoch state:** Current epoch number, best metric values

Key data flows:
1. **Training flow:** Images → Features → Logits → Loss → Gradients → Weight updates
2. **Validation flow:** Images → Features → Logits → Metrics (no weight updates)
3. **Checkpoint flow:** State dicts → Serialized file → Loaded state dicts

## Scaling Considerations

| Scale | Architecture Adjustments |
|-------|--------------------------|
| Course project (100-10K images) | Single GPU, simple DataLoader, no distributed training needed |
| Research scale (10K-100K images) | DataLoader with more workers, consider batch size tuning, checkpoint more frequently |
| Production scale (100K+ images) | Data augmentation becomes critical, consider learning rate scheduling, possibly ensemble models |

### Scaling Priorities for This Project

1. **First bottleneck: Data loading speed.** Use `num_workers=4` in DataLoader, `pin_memory=True` for GPU training.
2. **Second bottleneck: Model size.** If training is slow, reduce model depth or use a lighter architecture like MobileNet or a custom small CNN.
3. **Third bottleneck: Hyperparameter tuning.** When base model works, tune learning rate, batch size, and augmentation strategies.

## Anti-Patterns

### Anti-Pattern 1: Training Without Validation

**What people do:** Train on all data, evaluate only on training set.

**Why it's wrong:** No way to detect overfitting. Model may memorize training data without learning generalizable features.

**Do this instead:** Always split data into train/validation/test. Validate after each epoch. Use validation loss to detect overfitting.

### Anti-Pattern 2: Normalizing Incorrectly

**What people do:** Using ImageNet mean/std for radar images, or normalizing to [0, 255] range.

**Why it's wrong:** Radar images have different pixel value distributions (dBZ reflectivity values, not standard RGB). Wrong normalization degrades model performance.

**Do this instead:** Compute actual mean/std from radar dataset, or use radar-appropriate normalization (e.g., min-max to [0, 1] based on valid dBZ range).

### Anti-Pattern 3: No Checkpointing

**What people do:** Train model in a single run without saving intermediate checkpoints.

**Why it's wrong:** Training interruptions lose all progress. No way to revert to better performing model.

**Do this instead:** Save checkpoints after each epoch or when validation metric improves. Save best model separately.

### Anti-Pattern 4: Ignoring Data Augmentation

**What people do:** Training only on original images without augmentation.

**Why it's wrong:** Small datasets overfit easily. Augmentation increases effective dataset size and improves generalization.

**Do this instead:** Apply random flips, rotations, and color jitter. Be cautious with radar-specific augmentations (e.g., vertical flips may not be physically meaningful for storm detection).

## Integration Points

### External Services

| Service | Integration Pattern | Notes |
|---------|---------------------|-------|
| N/A (course project) | N/A | No external services required |

### Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| Data → Model | PyTorch DataLoader yields tensors | DataLoader provides batched, preprocessed tensors |
| Model → Training | Forward pass returns logits | Loss computed externally, gradients computed via loss.backward() |
| Training → Checkpoint | torch.save(torch_model.state_dict(), path) | Standard PyTorch serialization |
| Evaluation → Metrics | sklearn.metrics functions | Confusion matrix, classification report |

## Build Order Implications

**Recommended phase order based on architecture:**

1. **Data Pipeline First** - Implement DataLoader and preprocessing before model. A working data pipeline lets you debug model independently.

2. **Simple Model Second** - Start with a minimal CNN or transfer learning to verify the pipeline works end-to-end.

3. **Training Infrastructure Third** - Add loss, optimizer, checkpointing. Get training loop working reliably.

4. **Augmentation Fourth** - Once basic training works, add data augmentation to improve model quality.

5. **Evaluation Fifth** - Add metrics calculation, visualization, and model selection based on validation performance.

This order means each phase produces a working system at the end, with progressive capability addition.

## Sources

- LeCun, Y., et al. "Deep learning." Nature, 2015. (General CNN architecture understanding)
- PyTorch Documentation: https://pytorch.org/docs/ (DataLoader, nn.Module patterns)
- torchvision.models: https://pytorch.org/vision/stable/models.html (Transfer learning examples)
- Meteorological radar image processing literature on CNN-based storm classification (verified via training data)

---

*Architecture research for: CNN-based Radar Image Analysis*
*Researched: 2026-03-30*
