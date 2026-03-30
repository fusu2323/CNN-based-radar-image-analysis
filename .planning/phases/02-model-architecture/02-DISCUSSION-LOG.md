# Phase 2: Model Architecture - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-03-30
**Phase:** 02-model-architecture
**Areas discussed:** Backbone architecture, Single-channel adaptation, Fine-tuning strategy, Classification head design, Input normalization

---

## Gray Area 1: Backbone Architecture

| Option | Description | Selected |
|--------|-------------|----------|
| EfficientNet-B0 | Better accuracy/compute tradeoff; recommended by CLAUDE.md and STACK.md | ✓ |
| ResNet-50 | Widely used baseline; well-understood | |
| ConvNeXt-Tiny | Modern architecture; good accuracy but newer/less proven for radar | |

**User's choice:** [auto] — EfficientNet-B0 (recommended default)
**Notes:** CLAUDE.md explicitly recommends EfficientNet-B0 as having better accuracy/compute tradeoff. STACK.md also recommends it for smaller datasets. ResNet-50 is a valid alternative but less efficient.

---

## Gray Area 2: Single-Channel Adaptation

| Option | Description | Selected |
|--------|-------------|----------|
| Modify first conv layer | Average 3-channel ImageNet weights for 1-channel input; preserves pretrained weights | ✓ |
| Repeat channel 3x | Replicate single channel to RGB; simple but ImageNet stats won't match | |
| Fresh initialization | Don't use pretrained weights; loses transfer learning benefit | |

**User's choice:** [auto] — Modify first conv layer (recommended default)
**Notes:** Most principled approach - preserves pretrained feature extraction for low-level patterns while adapting for single-channel radar input.

---

## Gray Area 3: Fine-Tuning Strategy

| Option | Description | Selected |
|--------|-------------|----------|
| Full fine-tuning | All layers trainable; model learns radar-specific features | ✓ |
| Freeze backbone | Only train head; faster but may not adapt well to radar | |
| Gradual unfreezing | Freeze initially, then unfreeze progressively; complex | |

**User's choice:** [auto] — Full fine-tuning (recommended default)
**Notes:** Radar images are fundamentally different from ImageNet natural images. Full fine-tuning allows the model to adapt all layers rather than forcing ImageNet feature reuse that may not transfer well.

---

## Gray Area 4: Classification Head Design

| Option | Description | Selected |
|--------|-------------|----------|
| MLP with dropout | Linear(1280, 256) → ReLU → Dropout(0.3) → Linear(256, 3); more expressive | ✓ |
| Simple linear | Single Linear(1280, 3) layer; less expressive | |
| MLP no dropout | Linear(1280, 256) → ReLU → Linear(256, 3); no regularization | |

**User's choice:** [auto] — MLP with dropout (recommended default)
**Notes:** More expressive head allows learning non-linear combinations of features. Dropout provides regularization which helps with small dataset and class imbalance.

---

## Gray Area 5: Input Normalization

| Option | Description | Selected |
|--------|-------------|----------|
| dBZ normalization only | Use Phase 1 [0,1] normalization; no ImageNet mean/std | ✓ |
| ImageNet normalization | Apply ImageNet stats (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) | |
| Hybrid | dBZ [0,1] then ImageNet standardization | |

**User's choice:** [auto] — dBZ normalization only (recommended default)
**Notes:** ImageNet normalization would destroy the physical meaning of dBZ values. The adapted first conv layer will learn appropriate scaling from the [0,1] radar data.

---

## Claude's Discretion

- Exact dropout placement (before or after ReLU) — standard pattern used
- Whether to add BatchNorm in head — deferred to Phase 3 if overfitting observed
- Learning rate for fine-tuning — Phase 3 decides (typically 10x lower than head)

## Deferred Ideas

None — discussion stayed within phase scope.
