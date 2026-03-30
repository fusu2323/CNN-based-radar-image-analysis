# Requirements — Weather Cloud Classification

## v1 Requirements

### Data Pipeline

- [x] **DATA-01**: Load cloud image dataset from directory structure (rain/, cloudy/, sunny/) using PyTorch DataLoader
- [x] **DATA-02**: Implement ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- [x] **DATA-03**: Use stratified train/validation/test split to maintain class proportions

### Data Augmentation

- [x] **AUG-01**: Implement image augmentation pipeline using albumentations (rotation, horizontal flip, brightness)

### Model Architecture

- [x] **MODEL-01**: Implement CNN architecture using torchvision pretrained backbone (EfficientNet-B0)
- [x] **MODEL-02**: Replace classification head for 3-class output (rain, cloudy, sunny)
- [x] **MODEL-03**: Support loading pretrained ImageNet weights with fine-tuning

### Training

- [x] **TRAIN-01**: Implement training loop with loss tracking, validation monitoring, and checkpointing
- [x] **TRAIN-02**: Use weighted loss function to handle class imbalance
- [x] **TRAIN-03**: Implement learning rate scheduling (ReduceLROnPlateau)
- [x] **TRAIN-04**: Save best model based on validation macro-F1 (not accuracy)

### Evaluation

- [x] **EVAL-01**: Generate confusion matrix and per-class precision/recall/F1 scores
- [x] **EVAL-02**: Use macro F1 as primary metric (not accuracy — class imbalance will mislead)
- [x] **EVAL-03**: Generate classification report

### Visualization

- [x] **VIZ-01**: Plot training curves (loss and accuracy per epoch for train/validation)
- [x] **VIZ-02**: Visualize confusion matrix as heatmap
- [x] **VIZ-03**: Display sample predictions with cloud images

### Project Structure

- [x] **STRUCT-01**: Create modular project structure: data/, models/, scripts/, notebooks/
- [x] **STRUCT-02**: Create requirements.txt with pinned dependencies
- [x] **STRUCT-03**: Provide train.py and evaluate.py scripts

## v2 Requirements (Deferred)

- [ ] **TRANS-01**: Experiment with MixUp/CutOut augmentation
- [ ] **ENS-01**: Try model ensemble (combine ResNet + EfficientNet predictions)
- [ ] **CROSS-01**: Implement k-fold cross-validation

## Out of Scope

| Exclusion | Reason |
|-----------|--------|
| Real-time weather data streaming | Course project, not production system |
| Web interface or API deployment | Focus is on model development |
| Multi-spectral image fusion | Adds complexity beyond course scope |
| Distributed training | Single GPU sufficient for dataset size |
| Production deployment | Out of scope for course assignment |

## Traceability

| REQ-ID | Phase | Status |
|--------|-------|--------|
| DATA-01 | 1 | Validated |
| DATA-02 | 1 | Validated |
| DATA-03 | 1 | Validated |
| AUG-01 | 1 | Validated |
| MODEL-01 | 2 | Validated |
| MODEL-02 | 2 | Validated |
| MODEL-03 | 2 | Validated |
| TRAIN-01 | 3 | Validated |
| TRAIN-02 | 3 | Validated |
| TRAIN-03 | 3 | Validated |
| TRAIN-04 | 3 | Validated |
| EVAL-01 | 4 | Complete |
| EVAL-02 | 4 | Complete |
| EVAL-03 | 4 | Complete |
| VIZ-01 | 4 | Complete |
| VIZ-02 | 4 | Complete |
| VIZ-03 | 4 | Complete |
| STRUCT-01 | 1 | Validated |
| STRUCT-02 | 1 | Validated |
| STRUCT-03 | 3 | Validated |
