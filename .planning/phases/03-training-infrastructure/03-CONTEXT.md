# Phase 3: Training Infrastructure - Context

**Gathered:** 2026-03-30
**Status:** Ready for planning

<domain>
## Phase Boundary

Build training infrastructure: training loop with loss tracking, weighted loss for class imbalance, learning rate scheduling, and best model checkpointing. Deliver `train.py` and `evaluate.py` scripts that are executable. Phase 3 trains the model from Phase 2 using data from Phase 1.

</domain>

<decisions>
## Implementation Decisions

### Learning Rate Scheduler
- **D-01:** Use `ReduceLROnPlateau` scheduler — reduces LR when validation macro-F1 plateaus for 3 epochs
- **D-02:** Monitor `val_f1` (macro F1 score), not loss — aligns scheduler with the actual optimization target
- **D-03:** Factor: 0.5 (halve LR on plateau), patience: 3 epochs, min_lr: 1e-6

### Class Weight Strategy
- **D-04:** Compute class weights using sqrt inverse frequency: `weight_i = 1 / sqrt(n_i)` for class i
- **D-05:** Apply weights to `CrossEntropyLoss` — `nn.CrossEntropyLoss(weight=class_weights)`
- **D-06:** Rationale: Gentle correction over full inverse frequency; hail gets meaningful boost without over-predicting

### Optimizer
- **D-07:** Use `AdamW` optimizer — Adam with decoupled weight decay
- **D-08:** Default betas: (0.9, 0.999), weight_decay: 1e-4
- **D-09:** Rationale: Adaptive LR per parameter works well for fine-tuning; AdamW's decoupled weight decay is the standard regularization approach

### Learning Rate Strategy
- **D-10:** Differential learning rates (layer-wise LR decay):
  - Backbone (EfficientNet-B0): `lr = 1e-5`
  - MLP head (Linear layers): `lr = 1e-3`
- **D-11:** Backbone gets 100x lower LR — preserves pretrained ImageNet features while head learns fast
- **D-12:** Use `torch.optim.AdamW` with `params` group dictionary to set per-group LR

### Training Loop
- **D-13:** Train for fixed number of epochs (e.g., 20-30) with early stopping based on val_f1 plateau
- **D-14:** Validate at end of each epoch — track train_loss, val_loss, val_f1 per epoch
- **D-15:** Save best model checkpoint based on highest val_f1 (not accuracy) — TRAIN-04 requirement

### Checkpointing
- **D-16:** Save full model state: `{epoch, model_state_dict, optimizer_state_dict, scheduler_state_dict, best_f1, config}`
- **D-17:** Checkpoint path: `models/best_radar_classifier.pt`

### Scripts
- **D-18:** `train.py` — training loop, writes checkpoints to `models/`
- **D-19:** `evaluate.py` — loads best checkpoint, runs full evaluation on test set

### Deferred to Phase 4
- Early stopping patience (TRAIN-01/TRAIN-03 boundary)
- Exact number of epochs (needs experimentation)
- Whether to log to TensorBoard (nice-to-have, not core)

### Claude's Discretion
- Exact batch size (default 32 from Phase 1, but 16/64 if memory constrained)
- Gradient clipping (if needed for stability)
- DataLoader num_workers (0-4 based on system)
- Logging format (print vs structured logger)

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Phase 1 Context
- `.planning/phases/01-data-pipeline-foundation/01-CONTEXT.md` — dBZ normalization range, temporal split, augmentation, batch_size=32, dataset class order
- `src/data/dataset.py` — RadarDataset class, class_to_idx mapping

### Phase 2 Context
- `.planning/phases/02-model-architecture/02-CONTEXT.md` — EfficientNet-B0 backbone, 1280-d features, MLP head: Linear(1280,256)->ReLU->Dropout(0.3)->Linear(256,3), class order ['heavy_rain', 'hail', 'normal'], full fine-tuning
- `models/efficientnet_b0.py` — RadarClassifier model with predict_proba() and predict() methods

### Requirements
- `.planning/REQUIREMENTS.md` §Training — TRAIN-01, TRAIN-02, TRAIN-03, TRAIN-04, STRUCT-03
- `.planning/ROADMAP.md` §Phase 3 — Success criteria: training loop, weighted loss, LR scheduling, best model by val_f1

### Stack
- `CLAUDE.md` §Recommended Stack — PyTorch 2.11.0, AdamW is standard optimizer
- `.planning/research/STACK.md` — Albumentations, PyTorch stack

No external specs — requirements fully captured in decisions above.

</canonical_refs>

<codebase_context>
## Existing Code Insights

### Reusable Assets
- `RadarClassifier` in `models/efficientnet_b0.py`: Complete model, 3-class logits output, pretrained backbone + MLP head
- `RadarDataset` in `src/data/dataset.py`: Produces (image, label) tensors, already normalized
- `get_train_transforms()` / `get_val_transforms()` in `src/data/transforms.py`: albumentations pipelines

### Established Patterns
- Single-channel radar images: `shape=(batch, 1, 224, 224)`
- Classes list: `['heavy_rain', 'hail', 'normal']` — class_to_idx: `{0: heavy_rain, 1: hail, 2: normal}`
- Model output: raw 3-class logits (NOT softmax probabilities)
- Class weights should follow dataset class order

### Integration Points
- train.py: Imports RadarClassifier from models, RadarDataset from src.data, DataLoader from torch.utils.data
- evaluate.py: Imports same + sklearn.metrics for classification_report, confusion_matrix
- Checkpoint format must include: model state, optimizer state, scheduler state, epoch, best_f1

### Key Constraints
- CrossEntropyLoss expects raw logits (already the model output)
- class_weights tensor must match class order: [heavy_rain_weight, hail_weight, normal_weight]
- ReduceLROnPlateau needs val_f1 as scalar — use sklearn.metrics.f1_score with average='macro'
</codebase_context>

<specifics>
## Specific Ideas

No specific user references — standard training infrastructure for a course project.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---
*Phase: 03-training-infrastructure*
*Context gathered: 2026-03-30*
