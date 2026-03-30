# CNN-Based Radar Image Analysis for Extreme Weather Detection

## What This Is

A course project implementing a CNN-based deep learning system to analyze radar images and automatically detect/classify extreme weather events (heavy rain and hail). The system processes meteorological radar echo images using convolutional neural networks for intelligent recognition.

## Why This Project Exists

- **Course**: 深度学习应用实践 (Deep Learning Application Practice)
- **Topic**: CNN-based radar image extreme weather recognition
- **Goal**: Build a working ML pipeline from data preprocessing to model deployment for weather classification

## Core Value

The ONE thing this project must deliver: A trained CNN model that can classify radar images into heavy rain, hail, or normal weather categories with reasonable accuracy.

## Key Constraints

- **Timeline**: Course assignment with standard deadline
- **Scope**: Academic project, not production system
- **Data**: Radar image dataset (format TBD - likely standard image formats)
- **Hardware**: Training on available GPU/CPU (no specialized cluster)

## Technology Stack

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Deep Learning Framework | PyTorch | Most common in academic settings, good debugging |
| Language | Python 3.8+ | Standard ML ecosystem |
| Data Processing | NumPy, Pandas, OpenCV | Image processing and numerical ops |
| Visualization | Matplotlib, Seaborn | Standard Python visualization |
| Project Structure | scripts/, models/, data/, notebooks/ | Modular organization |

## Project Structure

```
CNN-based-radar-image-analysis/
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

- Radar image data preprocessing and augmentation
- CNN model architecture design and training
- Extreme weather (heavy rain / hail) classification
- Model evaluation and visualization
- Training pipeline with checkpointing

## Out of Scope

- Real-time radar data streaming
- Web interface or API deployment
- Multi-radar fusion
- Severe weather prediction (not just detection)
- Production deployment infrastructure

## Requirements

### Active

- [ ] **DATA-01**: Load and preprocess radar image dataset (heavy_rain, hail, normal)
- [ ] **DATA-02**: Implement data augmentation pipeline (rotation, flip, brightness)
- [ ] **MODEL-01**: Design CNN architecture suitable for radar image classification
- [ ] **MODEL-02**: Implement training loop with loss tracking and checkpointing
- [ ] **MODEL-03**: Implement evaluation metrics (accuracy, precision, recall, F1)
- [ ] **TRAIN-01**: Train model with proper train/validation split
- [ ] **EVAL-01**: Generate confusion matrix and classification report
- [ ] **VIZ-01**: Visualize training curves (loss, accuracy over epochs)

### Out of Scope

- [External API integration] — Not needed for course assignment
- [Web deployment] — Focus is on model development, not deployment
- [Distributed training] — Single GPU sufficient for dataset size

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| PyTorch over TensorFlow | Better debugging, more common in academia | — Pending |
| Image classification task | Binary/multiclass classification is the core ML task | — Pending |
| Coarse phase structure | Course project, limited phases needed | — Pending |
| EfficientNet-B0 backbone | Better accuracy/compute tradeoff vs ResNet-50 | Validated in Phase 2 |
| 1-channel first conv adaptation | Average 3-channel ImageNet weights for 1-channel radar | Validated in Phase 2 |
| Full fine-tuning (all layers trainable) | Radar is fundamentally different from ImageNet | Validated in Phase 2 |
| MLP head: Linear(1280,256)->ReLU->Dropout(0.3)->Linear(256,3) | Expressive head with dropout regularization | Validated in Phase 2 |
| dBZ [0,1] normalization only | ImageNet normalization would destroy dBZ physical meaning | Validated in Phase 2 |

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

*Last updated: 2026-03-30 after initialization*
