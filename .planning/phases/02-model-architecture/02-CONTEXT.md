# Phase 2: Model Architecture - Context

**Gathered:** 2026-03-30
**Status:** Ready for planning

<domain>
## Phase Boundary

Build a CNN with pretrained ImageNet backbone and 3-class classification head for radar image classification. Deliver a model architecture in `models/` that accepts 224x224 radar images (single-channel, dBZ-normalized to [0,1]) and outputs heavy_rain/hail/normal predictions. This is the model foundation consumed by Phase 3 training.

</domain>

<decisions>
## Implementation Decisions

### Backbone Architecture
- **D-01:** Use EfficientNet-B0 as pretrained backbone (better accuracy/compute tradeoff vs ResNet-50; CLAUDE.md and STACK.md both recommend)
- **D-02:** Load torchvision pretrained EfficientNet-B0 with ImageNet weights

### Single-Channel Adaptation
- **D-03:** Modify first convolutional layer to accept 1-channel input while preserving pretrained weights
  - Approach: Average the 3-channel ImageNet conv1 weights and use for 1-channel input
  - Rationale: Principled approach that retains pretrained feature extraction for low-level patterns

### Fine-Tuning Strategy
- **D-04:** Full fine-tuning — all layers trainable (not freezing backbone)
- **D-05:** Rationale: Radar images are fundamentally different from ImageNet natural images; full fine-tuning allows the model to learn radar-specific features rather than forcing ImageNet feature reuse

### Classification Head Design
- **D-06:** MLP head: Linear(1280, 256) → ReLU → Dropout(0.3) → Linear(256, 3)
- **D-07:** EfficientNet-B0 features: 1280-d output before classifier
- **D-08:** Dropout rate: 0.3 (helps with small dataset and class imbalance noted in Phase 1)

### Input Normalization
- **D-09:** Use dBZ [0,1] normalization from Phase 1 pipeline (no ImageNet mean/std)
- **D-10:** Rationale: ImageNet normalization would destroy physical meaning of dBZ values; the adapted first conv layer will learn appropriate scaling
- **D-11:** ImageNet normalization stats NOT applied — model receives raw [0,1] single-channel radar data

### Class Configuration
- **D-12:** Class order: ['heavy_rain', 'hail', 'normal'] (from Phase 1 RadarDataset)
- **D-13:** Num classes: 3

### Claude's Discretion
- Exact dropout placement (before or after ReLU) — standard pattern used
- Whether to add BatchNorm in head — deferred to Phase 3 if overfitting observed
- Learning rate for fine-tuning — Phase 3 decides (typically 10x lower than head)
</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Phase 1 Context
- `.planning/phases/01-data-pipeline-foundation/01-CONTEXT.md` — Class order, image size (224), dBZ normalization range
- `src/data/dataset.py` — RadarDataset class with class_to_idx mapping
- `src/data/transforms.py` — Image size 224, ToTensorV2 used

### Stack & Research
- `.planning/research/STACK.md` §CNN Architecture Selection — EfficientNet-B0 recommended
- `.planning/research/PITFALLS.md` §Pitfall 3 Spatial Invariance — notes CNN pooling destroys positional context
- `.planning/research/PITFALLS.md` §Pitfall 7 Continuum Nature — heavy rain/hail confusion expected
- `CLAUDE.md` §CNN Architecture Selection — EfficientNet-B0 has better accuracy/compute tradeoff

### Requirements
- `.planning/REQUIREMENTS.md` §Model Architecture — MODEL-01, MODEL-02, MODEL-03
- `.planning/ROADMAP.md` §Phase 2 — Success criteria: ResNet-50 or EfficientNet-B0, 3-class head, fine-tuning enabled

No external specs — requirements fully captured in decisions above.

</canonical_refs>

<codebase_context>
## Existing Code Insights

### Reusable Assets
- `RadarDataset` in `src/data/dataset.py`: Provides (image, label) tensors with dBZ [0,1] normalization
- `get_train_transforms()` / `get_val_transforms()` in `src/data/transforms.py`: Return albumentations pipelines with resize to 224

### Established Patterns
- Single-channel radar images: `shape=(1, 224, 224)` after ToTensorV2
- Classes list: `['heavy_rain', 'hail', 'normal']`
- Dataset produces integer labels (0, 1, 2)

### Integration Points
- Phase 3 (Training) will import model from `models/` directory
- DataLoader from Phase 1 feeds directly into Phase 2 model
- Model output: 3-class logits for CrossEntropyLoss

### Key Constraints
- Images are single-channel, not RGB — must adapt pretrained backbone
- dBZ [0,1] normalization already applied — don't apply ImageNet normalization
- Class imbalance exists (hail rare) — head dropout helps marginally
</codebase_context>

<specifics>
## Specific Ideas

No specific references from user — standard transfer learning approach for radar imagery.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

---
*Phase: 02-model-architecture*
*Context gathered: 2026-03-30*
