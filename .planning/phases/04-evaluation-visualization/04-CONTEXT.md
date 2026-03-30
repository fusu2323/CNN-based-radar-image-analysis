# Phase 4: Evaluation & Visualization - Context

**Gathered:** 2026-03-30
**Status:** Ready for planning
**Note:** Project redirected from radar to cloud classification — context updated accordingly

<domain>
## Phase Boundary

Assess model performance with per-class metrics, confusion matrix, and training diagnostics. Deliver evaluation scripts that generate confusion matrix heatmap, training curves, and sample predictions saved to `results/`. Phase 4 consumes the trained model checkpoint from Phase 3.

</domain>

<decisions>
## Implementation Decisions

### Confusion Matrix Heatmap
- **D-01:** Use `seaborn.heatmap` for confusion matrix visualization
- **D-02:** Annotate each cell with raw count values
- **D-03:** Class labels on both axes: ['cloudy', 'rain', 'sunrise']
- **D-04:** Save to `results/confusion_matrix.png`

### Training Curves
- **D-05:** Append per-epoch metrics to `results/training_log.csv` during training
- **D-06:** CSV columns: `epoch,train_loss,train_acc,val_loss,val_acc,val_f1`
- **D-07:** Plot with matplotlib after training completes — separate visualization script
- **D-08:** Plot shows train_loss and val_loss on one subplot, train_acc and val_acc on second subplot, val_f1 on third subplot
- **D-09:** Save training curves to `results/training_curves.png`

### Sample Predictions
- **D-10:** Display 3 random samples per class (9 total)
- **D-11:** Each sample shows: cloud image, predicted label, actual label, confidence (softmax probability)
- **D-12:** Save to `results/sample_predictions.png` — 3x3 subplot grid
- **D-13:** Use `model.predict_proba()` for confidence scores

### Output Medium
- **D-14:** All plots saved to `results/` directory (not interactive display)
- **D-15:** Directory created automatically if it doesn't exist
- **D-16:** Image format: PNG at 150 DPI for report-quality output

### Metrics
- **D-17:** Primary metric: macro F1 score (per EVAL-02, already decided in Phase 3)
- **D-18:** Per-class precision, recall, F1 from sklearn.classification_report
- **D-19:** Test accuracy also reported (secondary metric)

### Scripts
- **D-20:** Extend `scripts/evaluate.py` to generate confusion matrix heatmap and sample predictions
- **D-21:** New script `scripts/plot_training_curves.py` reads CSV and generates training curves plot

### Integration Points
- **D-22:** Load best checkpoint from `models/best_cloud_classifier.pt` (per Phase 3)
- **D-23:** Use `get_test_transforms(img_size=224)` from `src.data.transforms`
- **D-24:** Use `RadarDataset` from `src.data.dataset` to load test images (class name unchanged)
- **D-25:** Class order: ['cloudy', 'rain', 'sunrise'] (per Phase 1 & 2, alphabetical)

### Already Implemented (from Phase 3)
- `evaluate.py` already computes: test_loss, accuracy, classification_report, confusion_matrix
- These are prerequisites — extending, not reimplementing

### Deferred
- TensorBoard logging (CSV approach chosen for simplicity)
- Interactive visualization (plt.show) — not needed for course report

### Claude's Discretion
- Exact subplot layout (3x3 grid vs single row)
- Color map for confusion matrix heatmap (default seaborn cmap)
- Image interpolation in sample predictions

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Phase 1 Context
- `.planning/phases/01-data-pipeline-foundation/01-CONTEXT.md` — ImageNet normalization, class order, image size 224
- `src/data/dataset.py` — RadarDataset class with class_to_idx mapping
- `src/data/transforms.py` — get_test_transforms function

### Phase 2 Context
- `.planning/phases/02-model-architecture/02-CONTEXT.md` — EfficientNet-B0 backbone, MLP head, predict_proba() method
- `models/efficientnet_b0.py` — CloudClassifier with predict_proba() and predict() methods

### Phase 3 Context
- `.planning/phases/03-training-infrastructure/03-CONTEXT.md` — Best model checkpoint at models/best_cloud_classifier.pt, val_f1 as primary metric
- `scripts/train.py` — training loop, CSV logging for training curves
- `scripts/evaluate.py` — existing evaluation script to extend

### Requirements
- `.planning/REQUIREMENTS.md` §Evaluation — EVAL-01, EVAL-02, EVAL-03, VIZ-01, VIZ-02, VIZ-03
- `.planning/ROADMAP.md` §Phase 4 — Success criteria: confusion matrix heatmap, per-class metrics, training curves, sample predictions

### Stack
- `CLAUDE.md` §Recommended Stack — matplotlib 3.10.8, seaborn 0.13.2 for visualization

No external specs — requirements fully captured in decisions above.

</canonical_refs>

<codebase_context>
## Existing Code Insights

### Reusable Assets
- `CloudClassifier` in `models/efficientnet_b0.py`: has `predict_proba()` returning softmax probabilities and `predict()` returning class indices (class name RadarClassifier unchanged)
- `evaluate.py` in `scripts/`: computes test_loss, accuracy, classification_report, confusion_matrix — to be extended with visualization
- `get_test_transforms()` in `src/data/transforms.py`: returns albumentations pipeline for test-time augmentation
- `RadarDataset` in `src/data/dataset.py`: provides test images with ImageNet normalization

### Established Patterns
- Class list: `['cloudy', 'rain', 'sunrise']`
- Model output: raw 3-class logits (CrossEntropyLoss format)
- 3-channel images: shape=(3, 224, 224) for ImageNet pretrained models
- Results directory: `results/` for outputs

### Integration Points
- Extend `scripts/evaluate.py`: add confusion_matrix heatmap via seaborn, add sample predictions via matplotlib
- New `scripts/plot_training_curves.py`: reads `results/training_log.csv`, generates `results/training_curves.png`
- Checkpoint loading: `torch.load('models/best_cloud_classifier.pt')` → `model.load_state_dict(...)`

### Key Constraints
- Evaluate script already imports: sklearn.metrics (classification_report, confusion_matrix), torch, numpy
- Need to add: seaborn, matplotlib.image for saving sample predictions
- predict_proba() returns numpy array of shape (3,) — use argmax for predicted class

</codebase_context>

<specifics>
## Specific Ideas

Dataset: Kaggle multiclass-weather-dataset — outdoor camera photos classified as Sunrise/Cloudy/Shine/Rain.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---
*Phase: 04-evaluation-visualization*
*Context gathered: 2026-03-30*
*Note: Project redirected from radar to cloud classification — class labels updated*
