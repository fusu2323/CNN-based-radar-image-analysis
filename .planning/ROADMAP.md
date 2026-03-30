# Roadmap: CNN-Based Radar Image Analysis

## Overview

Journey from raw radar images to a trained, evaluated CNN classifier. The project starts with a robust data pipeline that handles radar-specific preprocessing (dBZ scale preservation, temporal splits to prevent data leakage), then builds a transfer learning model (ResNet-50 or EfficientNet-B0), adds class-imbalance-aware training with checkpointing, and finishes with full evaluation and visualization.

## Phases

- [x] **Phase 1: Data Pipeline Foundation** - Load, normalize, split radar data; establish project structure (completed 2026-03-30)
- [x] **Phase 2: Model Architecture** - Build CNN with pretrained backbone and 3-class classification head (completed 2026-03-30)
- [ ] **Phase 3: Training Infrastructure** - Training loop, weighted loss, LR scheduling, best-model checkpointing
- [ ] **Phase 4: Evaluation & Visualization** - Per-class metrics, confusion matrix, training curves, sample predictions

## Phase Details

### Phase 1: Data Pipeline Foundation
**Goal**: Users can load radar images with correct dBZ normalization and temporal train/validation split
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03, AUG-01, AUG-02, STRUCT-01, STRUCT-02
**Success Criteria** (what must be TRUE):
  1. Radar images load from directory structure (heavy_rain/, hail/, normal/) via PyTorch DataLoader
  2. dBZ values normalized to [0,1] preserving radar reflectivity scale (clip -30 to 80 dBZ)
  3. Train/validation split uses temporal ordering (not random) to prevent data leakage
  4. Augmentation pipeline uses only physics-preserving transforms (horizontal flip, 90-degree rotations)
  5. Project has modular structure: data/, models/, scripts/, notebooks/
  6. requirements.txt contains pinned dependencies (PyTorch, albumentations, scikit-learn, etc.)
**Plans**: 3 plans

Plans:
- [x] 01-01: Data loading and directory structure setup (DATA-01, STRUCT-01)
- [x] 01-02: dBZ-aware normalization and temporal split (DATA-02, DATA-03)
- [x] 01-03: Physics-preserving augmentation pipeline (AUG-01, AUG-02, STRUCT-02)

### Phase 2: Model Architecture
**Goal**: Users have a pretrained CNN backbone ready for training with 3-class classification head
**Depends on**: Phase 1
**Requirements**: MODEL-01, MODEL-02, MODEL-03
**Success Criteria** (what must be TRUE):
  1. Model uses ResNet-50 or EfficientNet-B0 pretrained on ImageNet as backbone
  2. Classification head outputs 3 classes (heavy_rain, hail, normal)
  3. Model supports loading pretrained ImageNet weights with fine-tuning enabled
**Plans**: 2 plans

Plans:
- [x] 02-01: CNN backbone with pretrained weights (MODEL-01, MODEL-03)
- [x] 02-02: 3-class classification head (MODEL-02)

### Phase 3: Training Infrastructure
**Goal**: Users can train the model with class-imbalance handling and save the best model by validation macro-F1
**Depends on**: Phase 2
**Requirements**: TRAIN-01, TRAIN-02, TRAIN-03, TRAIN-04, STRUCT-03
**Success Criteria** (what must be TRUE):
  1. Training loop runs with loss tracking and validation monitoring per epoch
  2. Weighted CrossEntropyLoss compensates for class imbalance (hail is rare)
  3. Learning rate scheduling (ReduceLROnPlateau or CosineAnnealing) is applied
  4. Best model checkpoint saves based on highest validation macro-F1 (not accuracy)
  5. train.py and evaluate.py scripts exist and are executable
**Plans**: 3 plans

Plans:
- [x] 03-01: Training loop with checkpointing (TRAIN-01, STRUCT-03)
- [ ] 03-02: Weighted loss and class imbalance handling (TRAIN-02)
- [ ] 03-03: Learning rate scheduling and best-model selection (TRAIN-03, TRAIN-04)

### Phase 4: Evaluation & Visualization
**Goal**: Users can assess model performance with per-class metrics, confusion matrix, and training diagnostics
**Depends on**: Phase 3
**Requirements**: EVAL-01, EVAL-02, EVAL-03, VIZ-01, VIZ-02, VIZ-03
**Success Criteria** (what must be TRUE):
  1. Confusion matrix shows per-class predictions with correct/incorrect breakdowns
  2. Per-class precision, recall, and F1 scores are reported (macro F1 is primary)
  3. Classification report shows full metrics per class
  4. Training curves display loss and accuracy for train/validation across epochs
  5. Sample radar images display with predicted vs actual labels
**Plans**: 3 plans

Plans:
- [ ] 04-01: Confusion matrix and per-class metrics (EVAL-01, EVAL-02, EVAL-03)
- [ ] 04-02: Training curves visualization (VIZ-01)
- [ ] 04-03: Confusion matrix heatmap and sample predictions (VIZ-02, VIZ-03)

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Data Pipeline | 3/3 | Complete   | 2026-03-30 |
| 2. Model Architecture | 2/2 | Complete   | 2026-03-30 |
| 3. Training Infrastructure | 0/3 | Not started | - |
| 4. Evaluation | 0/3 | Not started | - |
