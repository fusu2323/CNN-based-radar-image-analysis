# Requirements — CNN-Based Radar Image Analysis

## v1 Requirements

### Data Pipeline

- [ ] **DATA-01**: Load radar image dataset from directory structure (heavy_rain/, hail/, normal/) using PyTorch DataLoader
- [ ] **DATA-02**: Implement dBZ-aware normalization (preserve radar reflectivity scale, convert to tensor format)
- [ ] **DATA-03**: Use temporal split for train/validation/test to prevent data leakage (critical for weather data)

### Data Augmentation

- [ ] **AUG-01**: Implement image augmentation pipeline using albumentations (rotation, horizontal flip, brightness)
- [ ] **AUG-02**: Ensure augmentation preserves radar image physics (no 90°+ rotations that create impossible storm configs)

### Model Architecture

- [ ] **MODEL-01**: Implement CNN architecture using torchvision pretrained backbone (ResNet-50 or EfficientNet-B0)
- [ ] **MODEL-02**: Replace classification head for 3-class output (heavy_rain, hail, normal)
- [ ] **MODEL-03**: Support loading pretrained ImageNet weights with fine-tuning

### Training

- [ ] **TRAIN-01**: Implement training loop with loss tracking, validation monitoring, and checkpointing
- [ ] **TRAIN-02**: Use weighted loss function to handle class imbalance (hail is naturally rare)
- [ ] **TRAIN-03**: Implement learning rate scheduling (ReduceLROnPlateau or CosineAnnealing)
- [ ] **TRAIN-04**: Save best model based on validation macro-F1 (not accuracy)

### Evaluation

- [ ] **EVAL-01**: Generate confusion matrix and per-class precision/recall/F1 scores
- [ ] **EVAL-02**: Use macro F1 as primary metric (not accuracy — class imbalance will mislead)
- [ ] **EVAL-03**: Generate classification report

### Visualization

- [ ] **VIZ-01**: Plot training curves (loss and accuracy per epoch for train/validation)
- [ ] **VIZ-02**: Visualize confusion matrix as heatmap
- [ ] **VIZ-03**: Display sample predictions with radar images

### Project Structure

- [ ] **STRUCT-01**: Create modular project structure: data/, models/, scripts/, notebooks/
- [ ] **STRUCT-02**: Create requirements.txt with pinned dependencies
- [ ] **STRUCT-03**: Provide train.py and evaluate.py scripts

## v2 Requirements (Deferred)

- [ ] **TRANS-01**: Experiment with MixUp/CutOut augmentation
- [ ] **ENS-01**: Try model ensemble (combine ResNet + EfficientNet predictions)
- [ ] **CROSS-01**: Implement k-fold cross-validation

## Out of Scope

| Exclusion | Reason |
|-----------|--------|
| Real-time radar data streaming | Course project, not production system |
| Web interface or API deployment | Focus is on model development |
| Multi-radar fusion | Adds complexity beyond course scope |
| Distributed training | Single GPU sufficient for dataset size |
| Production deployment | Out of scope for course assignment |

## Traceability

| REQ-ID | Phase | Status |
|--------|-------|--------|
| DATA-01 | 1 | — |
| DATA-02 | 1 | — |
| DATA-03 | 1 | — |
| AUG-01 | 1 | — |
| AUG-02 | 1 | — |
| MODEL-01 | 2 | — |
| MODEL-02 | 2 | — |
| MODEL-03 | 2 | — |
| TRAIN-01 | 3 | — |
| TRAIN-02 | 3 | — |
| TRAIN-03 | 3 | — |
| TRAIN-04 | 3 | — |
| EVAL-01 | 4 | — |
| EVAL-02 | 4 | — |
| EVAL-03 | 4 | — |
| VIZ-01 | 4 | — |
| VIZ-02 | 4 | — |
| VIZ-03 | 4 | — |
| STRUCT-01 | 1 | — |
| STRUCT-02 | 1 | — |
| STRUCT-03 | 3 | — |
