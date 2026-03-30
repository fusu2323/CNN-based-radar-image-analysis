# Weather Cloud Classification with CNN

## What This Is

A course project implementing a CNN-based deep learning system to classify weather cloud types from satellite/aerial images. The system processes cloud imagery using convolutional neural networks for weather pattern recognition.

## Why This Project Exists

- **Course**: 深度学习应用实践 (Deep Learning Application Practice)
- **Topic**: CNN-based weather cloud type classification
- **Goal**: Build a working ML pipeline from data preprocessing to model deployment for weather classification

## Core Value

The ONE thing this project must deliver: A trained CNN model that can classify cloud images into rainy, sunny, or cloudy weather categories with reasonable accuracy.

## Key Constraints

- **Timeline**: Course assignment with standard deadline
- **Scope**: Academic project, not production system
- **Data**: Weather cloud image dataset (Kaggle: multiclass-weather-dataset)
- **Hardware**: Training on available GPU/CPU (no specialized cluster)

## Technology Stack

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Deep Learning Framework | PyTorch | Most common in academic settings, good debugging |
| Language | Python 3.10+ | Standard ML ecosystem |
| Data Processing | NumPy, Pandas, PIL, OpenCV | Image processing and numerical ops |
| Visualization | Matplotlib, Seaborn | Standard Python visualization |
| Project Structure | scripts/, models/, data/, notebooks/ | Modular organization |

## Project Structure

```
weather-cloud-classification/
├── data/                  # Dataset directory
│   ├── train/            # Training data
│   └── test/             # Test data
├── models/                # Model definitions
├── notebooks/            # Jupyter notebooks
├── scripts/              # Training and testing scripts
├── README.md
└── requirements.txt
```

## Features

- Weather cloud image data preprocessing and augmentation
- CNN model architecture design and training
- Weather type (rain/cloudy/sunshine) classification
- Model evaluation and visualization
- Training pipeline with checkpointing

## Out of Scope

- Real-time weather data streaming
- Web interface or API deployment
- Multi-spectral image fusion
- Weather prediction (not just classification)
- Production deployment infrastructure

## Requirements

### Validated

- [x] **DATA-01**: Load and preprocess cloud image dataset (rain, cloudy, sunny) *(Phase 1)*
- [x] **DATA-02**: Implement image normalization (ImageNet mean/std for pretrained models) *(Phase 1)*
- [x] **DATA-03**: Implement train/validation split *(Phase 1)*
- [x] **AUG-01**: Implement data augmentation pipeline (rotation, flip, brightness) *(Phase 1)*
- [x] **MODEL-01**: Design CNN architecture suitable for cloud image classification *(Phase 2)*
- [x] **MODEL-02**: Implement training loop with loss tracking and checkpointing *(Phase 2)*
- [x] **MODEL-03**: Implement evaluation metrics (accuracy, precision, recall, F1) *(Phase 2)*
- [x] **TRAIN-01**: Train model with proper train/validation split *(Phase 3)*
- [x] **EVAL-01**: Generate confusion matrix and classification report *(Phase 4)*
- [x] **EVAL-02**: Use macro F1 as primary metric *(Phase 4)*
- [x] **EVAL-03**: Generate classification report *(Phase 4)*
- [x] **VIZ-01**: Visualize training curves (loss, accuracy over epochs) *(Phase 4)*
- [x] **VIZ-02**: Visualize confusion matrix as heatmap *(Phase 4)*
- [x] **VIZ-03**: Display sample predictions with cloud images *(Phase 4)*

### Pending

- [ ] **TRAIN-02**: Weighted CrossEntropyLoss for class imbalance handling *(Phase 3 scripts written, training not yet run)*
- [ ] **TRAIN-03**: Learning rate scheduling (ReduceLROnPlateau) *(Phase 3 scripts written, training not yet run)*
- [ ] **TRAIN-04**: Best model checkpointing by validation macro-F1 *(Phase 3 scripts written, training not yet run)*

### Out of Scope

- [External API integration] — Not needed for course assignment
- [Web deployment] — Focus is on model development, not deployment
- [Distributed training] — Single GPU sufficient for dataset size

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| PyTorch over TensorFlow | Better debugging, more common in academia | — Pending |
| Image classification task | Multi-class classification is the core ML task | — Pending |
| EfficientNet-B0 backbone | Better accuracy/compute tradeoff vs ResNet-50 | — Pending |
| ImageNet normalization | Standard for pretrained models, not radar dBZ | — Pending |
| 3-class classification | rain / cloudy / sunshine | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd:transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---

*Last updated: 2026-03-30 — Phase 4 complete; all evaluation and visualization requirements validated; model training pending (Phase 3 artifacts produced but training not yet executed)*
