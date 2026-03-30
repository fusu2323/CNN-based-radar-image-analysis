# Phase 3: Training Infrastructure - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-03-30
**Phase:** 03-training-infrastructure
**Mode:** discuss
**Areas discussed:** LR Scheduler, Class Weights, Optimizer, LR Strategy

---

## LR Scheduler

| Option | Description | Selected |
|--------|-------------|----------|
| ReduceLROnPlateau (Recommended) | Reduces LR when val_f1 plateaus for 3+ epochs. Direct, adaptive — aligns with the metric we optimize. | ✓ |
| CosineAnnealing | Smooth decay over fixed epochs. Theoretically elegant but doesn't respond to actual progress. | |
| StepLR | Reduces LR by fixed factor every N epochs. Simpler but less adaptive. | |

**User's choice:** ReduceLROnPlateau (Recommended)

---

## Class Weights

| Option | Description | Selected |
|--------|-------------|----------|
| sqrt Inverse frequency (Recommended) | weight_i = 1/sqrt(n_i). Gentle correction — hail gets moderate boost without over-predicting. | ✓ |
| Effective number of samples | weight_i = (1-beta^n_i)/(1-beta). Modern approach, prevents extreme over-weighting of rare classes. | |
| Full inverse frequency | weight_i = 1/n_i. Aggressive — hail gets strong signal but risks over-predicting hail. | |
| Manual/class-frequency weighted | Specify exact weights like [1.0, 3.0, 1.0] for heavy_rain, hail, normal. Most control but requires guessing. | |

**User's choice:** sqrt Inverse frequency (Recommended)

---

## Optimizer

| Option | Description | Selected |
|--------|-------------|----------|
| AdamW (Recommended) | Adam with decoupled weight decay. Adaptive LR per parameter, converges fast, good defaults. | ✓ |
| Adam | Standard Adam. Fast convergence but weight decay is coupled with LR. | |
| SGD with momentum | Often generalizes better for deep learning, but needs more tuning. Riskier for course project. | |

**User's choice:** AdamW (Recommended)

---

## LR Strategy

| Option | Description | Selected |
|--------|-------------|----------|
| Differential LR (Recommended) | Lower LR for backbone (1e-5), higher for head (1e-3). Standard fine-tuning practice — preserves pretrained features while head learns fast. | ✓ |
| Single global LR | Same LR for all layers (e.g., 1e-4). Simpler but backbone pretrained features might get disrupted. | |
| Head warmup, then full | Train head only for 2-3 epochs, then unfreeze backbone with low LR. More complex but ensures head learns first. | |

**User's choice:** Differential LR (Recommended)

---

## Claude's Discretion

Areas where user deferred to Claude:
- Exact batch size (default 32 from Phase 1, but 16/64 if memory constrained)
- Gradient clipping (if needed for stability)
- DataLoader num_workers (0-4 based on system)
- Logging format (print vs structured logger)

## Deferred Ideas

None — discussion stayed within phase scope.
