# Feature Research

**Domain:** CNN-based radar image extreme weather classification
**Researched:** 2026-03-30
**Confidence:** MEDIUM

## Feature Landscape

### Table Stakes (Users Expect These)

Features users assume exist. Missing these = product feels incomplete.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| Image loading and normalization | Fundamental requirement - cannot train without loading data | LOW | Standard PIL/OpenCV + normalization to [0,1] or ImageNet stats |
| Basic data augmentation (flip, rotation) | Prevents overfitting, improves generalization | LOW | Horizontal/vertical flip, rotation 15-30 degrees |
| CNN model architecture | Core of the classification system | MEDIUM | ResNet, EfficientNet, VGG - see STACK.md |
| Training loop with loss tracking | Essential for model development | LOW | CrossEntropyLoss, Adam optimizer, epoch-level logging |
| Train/validation split | Required to detect overfitting | LOW | 80/20 or 70/30 split with stratification |
| Evaluation metrics (accuracy, precision, recall, F1) | Standard ML evaluation | LOW | Sklearn metrics |
| Confusion matrix visualization | Understands classification errors | LOW | Seaborn heatmap |
| Classification report | Detailed per-class metrics | LOW | Sklearn classification_report |
| Training curves (loss, accuracy over epochs) | Diagnose training issues | LOW | Matplotlib line plots |
| Model checkpointing | Save best model, resume training | LOW | Save state_dict, best validation accuracy |
| Inference/prediction pipeline | Use trained model on new images | LOW | Load checkpoint, preprocess, predict |

### Differentiators (Competitive Advantage)

Features that set the product apart. Not required, but valuable.

| Feature | Value Proposition | Complexity | Notes |
|---------|-------------------|------------|-------|
| Transfer learning (pretrained weights) | Faster training, better accuracy with limited data | MEDIUM | ImageNet pretrained ResNet/EfficientNet as starting point |
| Advanced augmentation (CutOut, MixUp, CutMix) | Significantly reduces overfitting | MEDIUM | Albumentations library provides these |
| Radar-specific normalization | Properly scales reflectivity values (dBZ) | LOW | Typical range: 0-80 dBZ, normalize accordingly |
| Class imbalance handling | Prevents bias toward majority class | MEDIUM | Weighted loss, oversampling, SMOTE |
| Learning rate scheduling | Better convergence, final accuracy | MEDIUM | StepLR, CosineAnnealing, ReduceLROnPlateau |
| Cross-validation | Robust performance estimate | MEDIUM | K-fold stratified CV |
| Ensemble multiple models | Improved accuracy and robustness | HIGH | Average predictions from multiple architectures |
| Data visualization (sample images, augmented samples) | Debugging and presentation | LOW | Show original vs augmented images |
| Feature map visualization | Understand what CNN learned | MEDIUM | Visualize intermediate activations |
| Grad-CAM attention visualization | Explainable predictions | MEDIUM | Highlight important image regions |

### Anti-Features (Commonly Requested, Often Problematic)

Features that seem good but create problems.

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Real-time radar streaming | Exciting capability | Requires infrastructure, complex API, out of scope | Batch classification of collected data |
| Multi-radar data fusion | More accurate | Adds complexity, multiple data formats, alignment issues | Single radar source is sufficient for course project |
| Web deployment/API | Makes it accessible | Adds Flask/FastAPI, error handling, scaling concerns | Focus on model development, not deployment |
| Production MLOps pipeline | Professional best practice | Overkill for course project, CI/CD complexity | Manual model management |
| Object detection (bounding boxes) | More detailed | Detection is harder than classification, different problem | Stick to image classification |
| Segmentation of storm regions | Fine-grained analysis | Segmentation requires different architectures (U-Net) | Classification is appropriate for this scope |
| Uncertainty quantification | Rigorous predictions | Requires Bayesian methods, additional complexity | Point predictions are sufficient |

## Feature Dependencies

```
Data Loading & Preprocessing
    └──requires──> Basic Augmentation
                        └──requires──> CNN Model Architecture
                                                └──requires──> Training Loop
                                                                        └──requires──> Evaluation & Metrics

Transfer Learning
    └──enhances──> CNN Model Architecture (better starting weights)

Advanced Augmentation
    └──enhances──> Training Loop (reduces overfitting)

Learning Rate Scheduling
    └──enhances──> Training Loop (better convergence)

Class Imbalance Handling
    └──requires──> Training Loop (weighted loss)

Cross-Validation
    └──requires──> Evaluation & Metrics (robust estimate)

Ensemble
    └──requires──> Multiple trained models
```

### Dependency Notes

- **Data Loading requires Preprocessing:** Cannot augment without first loading and normalizing images
- **Augmentation requires Model:** Augmentation improves training, but you need a model to train
- **Evaluation requires Training:** Cannot evaluate without a trained model
- **Transfer Learning enhances Model:** Provides better starting weights, not a replacement architecture
- **Advanced Augmentation reduces Overfitting:** Works within the training loop
- **Ensemble requires Multiple Models:** Must train 2+ different models, then combine predictions

## MVP Definition

### Launch With (v1)

Minimum viable product - what is needed to validate the concept.

- [ ] Image loading and normalization - Essential foundation
- [ ] Basic augmentation (flip, rotation) - Prevents overfitting
- [ ] CNN model (ResNet-18 or similar) - Core classification
- [ ] Training loop with checkpointing - Produces trained model
- [ ] Basic metrics (accuracy, confusion matrix) - Validates concept

### Add After Validation (v1.x)

Features to add once core is working.

- [ ] Transfer learning with pretrained weights - Improve accuracy
- [ ] Advanced augmentation (MixUp, CutOut) - Further reduce overfitting
- [ ] Learning rate scheduling - Better convergence
- [ ] Class weighting for imbalance - Handle skewed datasets
- [ ] Training curve visualization - Better debugging

### Future Consideration (v2+)

Features to defer until product-market fit is established.

- [ ] Ensemble of multiple architectures - Max accuracy gains
- [ ] Cross-validation - Robust performance estimate
- [ ] Feature map visualization - Interpretability
- [ ] Grad-CAM attention - Explainable predictions
- [ ] Multiple model comparison - Academic rigor

## Feature Prioritization Matrix

| Feature | User Value | Implementation Cost | Priority |
|---------|------------|---------------------|----------|
| Image loading and normalization | HIGH | LOW | P1 |
| Basic augmentation (flip, rotation) | HIGH | LOW | P1 |
| CNN model architecture | HIGH | MEDIUM | P1 |
| Training loop with checkpointing | HIGH | LOW | P1 |
| Evaluation metrics (accuracy, confusion matrix) | HIGH | LOW | P1 |
| Train/validation split | HIGH | LOW | P1 |
| Classification report | MEDIUM | LOW | P1 |
| Transfer learning (pretrained) | HIGH | MEDIUM | P2 |
| Advanced augmentation | MEDIUM | MEDIUM | P2 |
| Learning rate scheduling | MEDIUM | LOW | P2 |
| Class imbalance handling | MEDIUM | MEDIUM | P2 |
| Training curve visualization | MEDIUM | LOW | P2 |
| Cross-validation | MEDIUM | MEDIUM | P3 |
| Ensemble models | MEDIUM | HIGH | P3 |
| Feature map visualization | LOW | MEDIUM | P3 |
| Grad-CAM attention | LOW | MEDIUM | P3 |

**Priority key:**
- P1: Must have for launch
- P2: Should have, add when possible
- P3: Nice to have, future consideration

## Competitor Feature Analysis

| Feature | Academic Papers | Weather Services | Our Approach |
|---------|----------------|-----------------|--------------|
| Basic CNN classification | Standard (ResNet, VGG) | N/A (operational systems use simpler methods) | ResNet-18/34 from scratch or pretrained |
| Transfer learning | Commonly used | Rarely (proprietary systems) | Pretrained ImageNet weights |
| Data augmentation | Standard (flip, rotate) | Often minimal | Flip, rotation, + advanced |
| Multi-channel radar (3D) | Used in research papers | N/A | Single-channel reflectivity (simpler) |
| Ensemble methods | Used in research | Sometimes | Multiple model ensemble (defer to v2) |
| Real-time processing | Research interest | Critical for operations | Batch processing only |
| Explainability (Grad-CAM) | Increasingly common | Rarely published | Deferred to v2 |

## Sources

**Confidence Level: MEDIUM** (Limited direct sources due to WebSearch API issues; based on PyTorch docs, arXiv papers, GitHub repositories, and standard ML practices)

- PyTorch torchvision models documentation
- arXiv:1911.06185 - CNN for convective storm classification using 3D Doppler radar
- arXiv:2109.09791 - Ensemble deep learning for severe thunderstorm prediction
- Albumentations library documentation
- GitHub: nicolas998/Radar - Radar image processing tools
- GitHub: henrypan1993/remote-sensing-learning-notes
- Standard ML practices (train/val split, cross-validation, metrics)

---
*Feature research for: CNN-based radar image extreme weather classification*
*Researched: 2026-03-30*
