# Project Research Summary

**Project:** CNN-based Radar Image Analysis
**Domain:** CNN-based radar image extreme weather classification
**Researched:** 2026-03-30
**Confidence:** MEDIUM

## Executive Summary

This is a deep learning classification system for detecting extreme weather (hail, heavy rain, normal) from radar reflectivity images. Expert implementations use PyTorch with transfer learning from ImageNet-pretrained CNNs (ResNet-50 or EfficientNet-B0), but require domain-specific preprocessing that preserves the logarithmic dBZ scale rather than treating radar images as standard RGB. The recommended approach prioritizes data pipeline integrity first, then model development, with careful attention to class imbalance (hail is rare) and radar-physics-aware augmentation.

Key risks include: (1) ignoring the dBZ reflectivity scale which destroys physical meaning, (2) random train/test splits that leak temporal correlations allowing the model to memorize storm systems rather than learning weather physics, and (3) augmentation that violates meteorological constraints (e.g., arbitrary rotations flip storm motion direction). Mitigate these by implementing radar-appropriate preprocessing, temporal data splits, and physics-preserving augmentation from the start.

## Key Findings

### Recommended Stack

The recommended stack is PyTorch 2.11.0 with torchvision 0.26.0 for pretrained CNNs, Python 3.10+, and standard scientific computing libraries (NumPy, Pillow, OpenCV, albumentations, matplotlib, seaborn, pandas, scikit-learn). PyTorch is preferred over TensorFlow for its debugging capabilities and dynamic computation graph. Albumentations is recommended over torchvision transforms for faster and more diverse augmentation.

**Core technologies:**
- **PyTorch 2.11.0** — Deep learning framework with CUDA 12.6/12.8/13.0 support for GPU training
- **torchvision 0.26.0** — Provides pretrained ResNet/EfficientNet with ImageNet weights; essential for transfer learning
- **albumentations** — Data augmentation library recommended over torchvision transforms for speed and variety
- **scikit-learn 1.8.0** — Train/test splitting, metrics (precision, recall, F1), confusion matrix
- **matplotlib/seaborn** — Training curves, confusion matrix heatmaps, radar image visualization

### Expected Features

**Must have (table stakes):**
- Image loading and normalization (respecting dBZ scale) — without this, model learns nothing useful
- Basic augmentation (horizontal flip, 90-degree rotations only) — arbitrary rotations violate storm physics
- CNN model architecture (ResNet-18/50 or EfficientNet-B0) — core classification engine
- Training loop with checkpointing — produces trained model and enables resume
- Train/validation split (temporal, not random) — avoid data leakage
- Evaluation metrics (accuracy, precision, recall, F1 per class) — accuracy alone is misleading with class imbalance
- Confusion matrix and classification report — understand where model fails

**Should have (competitive):**
- Transfer learning with pretrained ImageNet weights — faster training, better accuracy with limited data
- Radar-specific normalization — preserve dBZ physical meaning
- Class imbalance handling (weighted loss) — hail is 5-10% of samples
- Learning rate scheduling (StepLR, CosineAnnealing) — better convergence
- Training curve visualization — diagnose training issues

**Defer (v2+):**
- Ensemble multiple models — maximum accuracy but high complexity
- Cross-validation — robust estimates but significant compute
- Grad-CAM attention visualization — explainable predictions
- Feature map visualization — interpretability

### Architecture Approach

The system follows a layered architecture: Data Pipeline Layer (DataLoader, Preprocessor, Augmentor) feeding a Model Layer (CNN Backbone, Classification Head) which is trained by a Training Layer (Loss, Optimizer, Scheduler, Checkpoints) and evaluated by an Evaluation Layer (Metrics, Confusion Matrix, Training Curves). The recommended project structure separates concerns by pipeline stage: `src/data/`, `src/models/`, `src/training/`, `src/evaluation/`, with `scripts/` for standalone executables and `outputs/` for generated artifacts.

**Major components:**
1. **DataLoader** — Loads radar images from disk with batching via PyTorch DataLoader
2. **Preprocessor** — Normalizes dBZ values to [0,1] preserving physical meaning; clips to valid range (-30 to 80 dBZ)
3. **CNN Backbone** — ResNet-50 or EfficientNet-B0 with pretrained weights; replace final FC layer for 3-class output
4. **Classification Head** — GlobalAveragePooling to FC to Softmax for class probabilities
5. **Training Loop** — CrossEntropyLoss with weighted sampling for class imbalance, Adam optimizer, checkpoint manager

### Critical Pitfalls

1. **Ignoring dBZ reflectivity scale** — Treating radar data as standard RGB discards physical meaning. Use domain-specific normalization that clips to -30 to 80 dBZ range.

2. **Class imbalance not addressed (hail is rare)** — Without weighted loss, model achieves ~70% accuracy by ignoring hail. Calculate class distribution, use weighted CrossEntropyLoss, track macro F1 not accuracy.

3. **Data leakage through random train/test split** — Same storm system in train and test inflates metrics. Split by time (training on earlier dates) to force model to generalize to new weather patterns.

4. **Augmentation breaking physical constraints** — Arbitrary rotations flip storm motion direction. Only use 90-degree rotations (radar is azimuthally symmetric) and horizontal flips. Never use brightness/contrast adjustments.

5. **Spatial invariance destroying meteorological context** — CNN pooling destroys positional information. Storm near radar vs 200km away has different meaning. Use minimal pooling, avoid random crops.

## Implications for Roadmap

Based on research, the recommended phase structure follows the data-dependency chain: data pipeline must work before model, model before training, training before evaluation. Each phase should produce a working end-to-end system.

### Phase 1: Data Pipeline Foundation
**Rationale:** No model can succeed without correct data. The data pipeline is the foundation everything else builds on. Critical pitfalls (dBZ scale, temporal split) must be addressed here.

**Delivers:** Working DataLoader with radar-appropriate preprocessing, temporal train/test split, initial dataset statistics

**Addresses:** Image loading/normalization from FEATURES.md, Pitfalls 1 (dBZ scale) and 4 (data leakage)

**Avoids:** Building a model on broken data foundation

### Phase 2: Baseline Model with Transfer Learning
**Rationale:** Transfer learning provides better starting weights than training from scratch. A pretrained ResNet-50/EfficientNet-B0 with replaced classification head is the proven pattern for limited radar datasets.

**Delivers:** Working model architecture, initial training loop, checkpoint saving

**Uses:** ResNet-50 or EfficientNet-B0 from torchvision, CrossEntropyLoss, Adam optimizer

**Implements:** CNN Backbone + Classification Head architecture pattern

### Phase 3: Training Infrastructure with Class Balance
**Rationale:** Must establish class imbalance handling early or waste training cycles on a biased model. This phase adds weighted loss, learning rate scheduling, and robust validation metrics.

**Delivers:** Weighted loss training, LR scheduling, macro F1 tracking, confusion matrix analysis

**Addresses:** Class imbalance handling, learning rate scheduling from FEATURES.md P2 features

**Avoids:** Pitfall 2 (class imbalance) — detect via confusion matrix early

### Phase 4: Augmentation and Model Refinement
**Rationale:** With working training infrastructure, can now experiment with augmentation to reduce overfitting. Must use only radar-physics-safe augmentations.

**Delivers:** Albumentations pipeline with physics-preserving transforms, reduced overfitting

**Addresses:** Basic augmentation from FEATURES.md, advanced augmentation (CutOut, MixUp) as P2

**Avoids:** Pitfall 3 (spatial invariance) and Pitfall 5 (broken augmentation physics)

### Phase 5: Evaluation and Visualization
**Rationale:** With trained model, add full evaluation suite: per-class metrics, confusion matrix visualization, training curves, model export.

**Delivers:** Complete evaluation pipeline, model artifacts for inference, results documentation

**Addresses:** Confusion matrix, classification report, training curves from FEATURES.md table stakes

### Phase Ordering Rationale

- **Dependency order:** Data Pipeline (Phase 1) must succeed before Model (Phase 2) can be trained. Training (Phase 3) requires working model. Augmentation (Phase 4) is only meaningful after baseline training works. Evaluation (Phase 5) requires trained model.
- **Grouping rationale:** Each phase produces a working end-to-end system. Phase 1 can classify with a random model. Phase 2+3 produce a trainable model with proper loss. Phase 4+5 add polish and reliability.
- **Pitfall avoidance:** Phase 1 explicitly addresses dBZ scale and temporal split. Phase 3 explicitly addresses class imbalance. Phase 4 explicitly addresses augmentation physics.

### Research Flags

Phases likely needing deeper research during planning:
- **Phase 1 (Data Pipeline):** Dataset structure and metadata format not yet verified — may need to adapt preprocessing to actual data format discovered
- **Phase 4 (Augmentation):** Albumentations integration with radar data needs verification — may require custom transform implementation

Phases with standard patterns (skip research-phase):
- **Phase 2 (Baseline Model):** Transfer learning with ResNet is well-documented in PyTorch tutorials
- **Phase 3 (Training):** Weighted loss and LR scheduling are standard PyTorch patterns

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | All libraries verified via PyPI with specific versions; PyTorch/torchvision official sources |
| Features | MEDIUM | Based on standard ML practices and PyTorch docs; WebSearch API issues limited source verification |
| Architecture | MEDIUM | Established CNN patterns applied to radar domain; meteorological imaging literature cross-referenced |
| Pitfalls | MEDIUM | Well-documented ML pitfalls + meteorological consensus on radar-specific issues; would be HIGH with direct source verification |

**Overall confidence:** MEDIUM

The stack recommendations are highly confident due to official source verification. Features and architecture are medium confidence due to limited source access during research. Pitfalls are documented ML and meteorology patterns that are well-established but would benefit from direct source verification.

### Gaps to Address

- **Dataset format and metadata:** Actual radar image format not verified. May need to adapt preprocessing when dataset is examined. Handle by building configurable preprocessing in Phase 1.
- **Class distribution statistics:** Real-world hail frequency unknown. May need to adjust weighted loss parameters when actual distribution is measured. Plan to recalculate weights after dataset inspection.
- **Radar-specific augmentation validation:** Albumentations may not have built-in radar-safe transforms. May need custom transform implementation. Flag for Phase 4 planning.

## Sources

### Primary (HIGH confidence)
- PyTorch 2.11.0 documentation — https://pytorch.org/ — official deep learning framework docs
- torchvision 0.26.0 (PyPI) — https://pypi.org/project/torchvision/ — pretrained model source
- scikit-learn 1.8.0 (PyPI) — https://pypi.org/project/scikit-learn/ — metrics and splitting
- albumentations documentation — https://albumentations.ai/docs/ — augmentation library

### Secondary (MEDIUM confidence)
- arXiv:1911.06185 — CNN for convective storm classification using 3D Doppler radar
- arXiv:2109.09791 — Ensemble deep learning for severe thunderstorm prediction
- PyTorch transfer learning tutorial — https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html

### Tertiary (LOW confidence)
- Radar-specific dBZ normalization ranges (need NEXRAD documentation to verify -30 to 80 dBZ range)
- Class imbalance statistics (actual hail prevalence depends on dataset geographic and temporal scope)

---
*Research completed: 2026-03-30*
*Ready for roadmap: yes*
