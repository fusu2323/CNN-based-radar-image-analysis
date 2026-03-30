# Pitfalls Research

**Domain:** CNN-based Radar Image Classification for Extreme Weather Detection
**Researched:** 2026-03-30
**Confidence:** MEDIUM

Note: Web search encountered API errors during research. Findings are based on documented deep learning pitfalls applied to this specific domain, cross-referenced with meteorological radar image analysis literature. Confidence would increase to HIGH with verified sources.

## Critical Pitfalls

### Pitfall 1: Ignoring Radar Reflectivity Scale (dBZ)

**What goes wrong:**
Radar images encode reflectivity in dBZ (decibels of Z), a logarithmic scale. Treating these values as standard image intensity channels (0-255) discards their physical meaning and compresses the range inappropriately. Models learn spurious correlations instead of actual weather patterns.

**Why it happens:**
- Default image loading (PIL/OpenCV) treats radar data as RGB without domain-aware preprocessing
- Pre-trained CNNs expect normalized ImageNet-style input, not logarithmic dBZ values
- Developers unfamiliar with meteorology assume radar images are standard images

**How to avoid:**
```python
# Correct: Preserve dBZ scale with proper normalization
def preprocess_radar_image(image):
    # dBZ range typically -30 to 80 dBZ
    # Clip and normalize to [0, 1] preserving physical meaning
    dBZ_min, dBZ_max = -30, 80
    image = np.clip(image, dBZ_min, dBZ_max)
    image = (image - dBZ_min) / (dBZ_max - dBZ_min)
    return image
```
- Create domain-specific preprocessing that respects the dBZ scale
- Document the input range expected by your model

**Warning signs:**
- Loss decreases but model fails on held-out temporal data
- Visualization shows model focusing on arbitrary intensity bands
- No correlation between model attention and known storm features

**Phase to address:** Data preprocessing pipeline (DATA-01, DATA-02)

---

### Pitfall 2: Class Imbalance Not Addressed (Hail is Rare)

**What goes wrong:**
Hail events are statistically rare compared to heavy rain and normal weather. A naively trained CNN will predict majority classes and achieve ~70% accuracy by ignoring hail entirely. The model appears functional but is useless for its intended purpose.

**Why it happens:**
- Natural prevalence: hail may be 5-10% of samples vs 40%+ for each other class
- Cross-entropy loss without weighting treats all errors equally
- Accuracy metric masks poor minority class performance

**How to avoid:**
```python
# Option 1: Weighted loss function
class_counts = [count_normal, count_heavy_rain, count_hail]
weights = 1.0 / torch.tensor(class_counts, dtype=torch.float32)
weights = weights / weights.sum() * len(weights)
criterion = nn.CrossEntropyLoss(weight=weights)

# Option 2: Oversample minority class
# Option 3: Data augmentation biased toward minority class
```
- Calculate class distribution before training
- Use macro F1 or per-class metrics, not accuracy
- Consider using weighted random sampling for batches

**Warning signs:**
- Confusion matrix shows near-zero hail predictions
- Training loss plateaus at reasonable value but validation metrics poor for one class
- Model always predicts one or two classes

**Phase to address:** Model training (TRAIN-01, MODEL-02)

---

### Pitfall 3: Spatial Invariance Destroys Meteorological Context

**What goes wrong:**
CNNs are designed to be spatially invariant (recognize features anywhere in the image), but meteorological interpretation depends on absolute position. A storm near the radar is different from one 200km away. Heavy rain signatures at certain heights and locations have specific meanings that CNNs discard.

**Why it happens:**
- Standard CNN architectures (VGG, ResNet, etc.) use pooling and strided convolutions that destroy positional information
- Data augmentation with random crops loses geographic context
- Developers assume "image classification" is image classification regardless of domain

**How to avoid:**
- Avoid heavy cropping as augmentation; use padding instead
- If spatial context matters, consider architectures with positional awareness
- For small datasets, simpler architectures with fewer pooling layers may preserve more context
- Include radar location/elevation metadata as additional input if available

**Warning signs:**
- Model generalizes poorly to storms in different image locations
- Augmentation dramatically changes model performance (indicates position dependency)
- Meteorologists reviewing model confusion find physically implausible misclassifications

**Phase to address:** Data augmentation (DATA-02), Model architecture (MODEL-01)

---

### Pitfall 4: Data Leakage Through Random Train/Test Split

**What goes wrong:**
Randomly splitting radar images into train/test allows the same storm system to appear in both sets. The model learns storm-specific features rather than generalizable weather patterns, producing inflated evaluation metrics that don't reflect real performance.

**Why it happens:**
- Weather patterns cluster in time: same storm system produces many images over hours/days
- Random split places correlated samples in train and test
- Model "remembers" specific storms rather than learning weather physics

**How to avoid:**
```python
# Correct: Temporal split
train_end_date = "2024-06-01"
test_start_date = "2024-06-02"

# Or spatial split if data from multiple radars
# train on radar A, test on radar B
```
- Split by time: training on earlier dates, testing on later dates
- If multiple radars, split by radar station
- Verify no temporal overlap between train and test

**Warning signs:**
- Model performs significantly worse on data from different months/seasons
- Training accuracy much higher than test accuracy (overfitting to storm specifics)
- Per-sample confusion shows consecutive frames misclassified differently

**Phase to address:** Training pipeline (TRAIN-01)

---

### Pitfall 5: Augmentation Breaking Physical Constraints

**What goes wrong:**
Standard image augmentation (random rotation, flipping, color jittering) applied to radar images can create physically impossible weather patterns. A 180-degree rotation of a storm moving east creates an east-moving storm moving west, which violates meteorology.

**Why it happens:**
- Random horizontal flip: storms have directional asymmetry (inflow/outflow)
- Random rotation: changes apparent storm motion direction
- Brightness/contrast changes: destroys dBZ values which have physical meaning
- Standard augmentation libraries don't understand radar physics

**How to avoid:**
```python
# Radar-safe augmentations
def radar_safe_augment(image, target):
    # Only use augmentations that preserve weather physics
    # Horizontal flip (if storm motion is symmetric in that axis)
    image = np.fliplr(image)  # May be acceptable depending on storm type

    # Rotation: only 90 degrees if radar scan is azimuthally symmetric
    # Most radar products ARE symmetric at 90-degree increments

    # NEVER use:
    # - Random rotation by arbitrary angles
    # - Brightness/contrast adjustment (destroys dBZ meaning)
    # - Color jitter (not applicable to single-channel radar data)
```

- Restrict rotations to 90-degree increments (radar is azimuthally symmetric)
- Never apply intensity-based augmentation to radar data
- Only flip horizontally (if at all) and verify physics preservation

**Warning signs:**
- Augmented images look realistic but violate storm physics
- Model learns left-right or rotational asymmetry that doesn't exist in real data
- Heavy augmentation improves training but hurts validation

**Phase to address:** Data augmentation (DATA-02)

---

### Pitfall 6: Overfitting to Training Radar Characteristics

**What goes wrong:**
A model trained on radar data from one geographic region, radar type, or time period fails when tested on different data. The model has learned artifacts specific to the training source (noise patterns, typical storm types, geographic features) rather than universal weather signatures.

**Why it happens:**
- Different radars (NEXRAD, local C-band, S-band) have different noise characteristics
- Regional weather patterns vary (tornado alley vs tropical storms)
- Seasonal variation in storm types not represented in limited dataset

**How to avoid:**
- If possible, train on diverse radar sources
- Use normalization appropriate for each radar type
- Test on data from different time periods and locations
- Consider domain adaptation techniques if source shift is significant

**Warning signs:**
- Model performs well on test set but fails on new data from same radar
- Confusion patterns show systematic errors on specific conditions
- Visual inspection reveals model focusing on radar artifacts, not weather

**Phase to address:** Model evaluation (EVAL-01), potentially requiring dataset expansion

---

### Pitfall 7: Ignoring the Continuum Nature of Weather

**What goes wrong:**
Heavy rain and hail exist on a continuum. A thunderstorm producing hail may look nearly identical to one producing heavy rain. Forcing a discrete classification ignores this physical reality and forces the model to draw arbitrary boundaries.

**Why it happens:**
- The problem is framed as discrete classes when it should perhaps be ordinal or regression
- No consideration of confidence or uncertainty in predictions
- Binary decision thresholds set without meteorological justification

**How to avoid:**
- Consider ordinal classification (normal < heavy rain < hail as ordered)
- Use model outputs as probabilities, not point predictions
- Report confidence and use calibration curves
- If discrete classes required, ensure clear meteorological definitions

**Warning signs:**
- Confusion matrix shows heavy_rain <-> hail confusion (most common error)
- Model predictions are confidently wrong (high probability on wrong class)
- No "uncertain" option for borderline cases

**Phase to address:** Model architecture (MODEL-01), Evaluation (EVAL-01)

---

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Use pretrained ImageNet weights | Faster training, better features | Radar features differ fundamentally from natural images; may introduce bias | Never for radar domain - initialize fresh or use radar-pretrained |
| Train on single radar source | Simpler data pipeline | No generalization to other radars | Only for course demo if constrained |
| Ignore data preprocessing | Faster initial experiments | Model learns garbage | Never |
| Use accuracy as main metric | Easy to track | Completely misleading with class imbalance | Never for imbalanced weather data |
| Train for fixed epochs | Simple training loop | May overfit or underfit | Only with early stopping and validation monitoring |

---

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| GPU memory overflow | CUDA OOM errors | Batch size reduction, gradient accumulation | At batch size > 8-16 for typical radar images |
| Training time explosion | Each epoch takes hours | Use smaller input resolution, fewer epochs with early stopping | Training takes > 24 hours on available hardware |
| Validation metric fluctuation | Val accuracy jumps between epochs | Increase validation set size, use running average | Small validation set (< 500 samples) |
| Loss plateaus early | Training loss stalls at high value | Lower learning rate, check for NaN gradients | Learning rate too high or batch too small |

---

## "Looks Done But Isn't" Checklist

- [ ] **Data Loading:** Pipeline actually loads radar dBZ values, not just filename list - verify by printing value ranges
- [ ] **Class Balance:** Verified actual class counts, not assumed from problem statement - check distribution
- [ ] **Train/Test Split:** Uses temporal or spatial split, not random - verify no date overlap
- [ ] **Augmentation:** Radar-physics-validated augmentations only - review each augmentation
- [ ] **Metrics:** Macro F1 or per-class metrics reported, not just accuracy - check confusion matrix
- [ ] **Model Attention:** Verified model focuses on storm regions, not background - use GradCAM
- [ ] **Generalization:** Tested on held-out time period or different radar - if not, flag as limitation

---

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Class imbalance ignored | MEDIUM | Retrain with weighted loss; re-evaluate all metrics; may need dataset revision |
| Data leakage (random split) | LOW | Re-split temporally, retrain, re-evaluate - no data collection needed |
| Broken augmentation | LOW | Remove problematic augmentations, retrain - augmentation is just transforms |
| Pretrained weight mismatch | MEDIUM | Reinitialize from scratch or use radar-appropriate pretraining |
| dBZ scale ignored | MEDIUM | Add proper preprocessing, retrain - just a transform in data pipeline |

---

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| dBZ scale ignored | DATA-01 (Data Loading) | Print input value ranges; verify meteorological validity |
| Class imbalance | TRAIN-01 (Training) | Check confusion matrix early; use stratified sampling |
| Spatial invariance | MODEL-01 (Architecture) | Test on different storm locations; reduce pooling |
| Data leakage | TRAIN-01 (Split) | Verify temporal gap; check sample dates |
| Broken augmentation | DATA-02 (Augmentation) | Visual inspection of augmented samples; physics review |
| Radar-specific overfitting | EVAL-01 (Evaluation) | Test on different radar/time if possible |
| Continuum ignored | MODEL-01 (Architecture) | Check heavy_rain vs hail confusion rate |

---

## Sources

**Note:** Web search encountered API errors during research. The following represents domain knowledge from training data. For this course project, confidence in general patterns is MEDIUM. Verification against official meteorological deep learning resources recommended.

- General CNN pitfalls: Training data mismatch, class imbalance handling, data leakage (well-documented in ML literature)
- Radar-specific: dBZ scale importance, augmentation physics (meteorological community consensus)
- Weather classification: Temporal dependency, spatial invariance trade-offs (documented in atmospheric science ML papers)

**Recommended verification sources:**
- American Meteorological Society (AMS) papers on ML for weather prediction
- NEXRAD radar data documentation for dBZ scale interpretation
- PyTorch ImageNet pretrained model limitations when applied to non-natural images

---
*Pitfalls research for: CNN-based Radar Image Analysis for Extreme Weather Detection*
*Researched: 2026-03-30*
