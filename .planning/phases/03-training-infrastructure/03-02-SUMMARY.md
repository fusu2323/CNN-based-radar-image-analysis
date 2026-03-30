---
phase: 03-training-infrastructure
plan: "02"
subsystem: training
tags: [pytorch, crossentropyloss, class-weights, imbalanced-data]

# Dependency graph
requires:
  - phase: 03-01
    provides: scripts/train.py with unweighted CrossEntropyLoss
provides:
  - scripts/train.py: weighted CrossEntropyLoss with sqrt inverse frequency class weights
affects:
  - Phase 03-03 (LR scheduling and best model selection)

# Tech tracking
tech-stack:
  added: [numpy]
  patterns:
    - sqrt inverse frequency class weighting: 1/sqrt(n_i)
    - class_weights follow model.classes order ['heavy_rain', 'hail', 'normal']
    - weights tensor moved to same device as model before loss creation

key-files:
  created: []
  modified:
    - scripts/train.py: added Counter-based class weight computation and weighted CrossEntropyLoss

key-decisions:
  - "Class weights = 1/sqrt(n_i) per D-04 for gentle correction without over-predicting hail"
  - "Weights applied to CrossEntropyLoss via weight=class_weights per D-05"

patterns-established:
  - "Class weight computation must iterate over model.classes (not Counter keys) to ensure correct order"
  - "class_weights.to(device) before CrossEntropyLoss creation to match model device"

requirements-completed: [TRAIN-02]

# Metrics
duration: 3min
completed: 2026-03-30
---

# Phase 03 Plan 02: Weighted CrossEntropyLoss Summary

**sqrt inverse frequency class weights (1/sqrt(n_i)) applied to CrossEntropyLoss for class imbalance handling**

## Performance

- **Duration:** 3 min
- **Started:** 2026-03-30T06:43:44Z
- **Completed:** 2026-03-30T06:46:05Z
- **Tasks:** 1
- **Files modified:** 1

## Accomplishments

- Added sqrt inverse frequency class weights to CrossEntropyLoss in train.py
- class_weights computed as 1/sqrt(n_i) following model.classes order ['heavy_rain', 'hail', 'normal']
- class_weights tensor moved to same device as model before loss creation
- Prints class_counts and class_weights at training startup for visibility

## Task Commits

Each task was committed atomically:

1. **Task 1: Add sqrt inverse frequency class weights to train.py** - `8e2e436` (feat)

**Plan metadata:** Not applicable (final plan commit)

## Files Created/Modified

- `scripts/train.py` - Added Counter-based class weight computation (lines 65-82), imports for Counter and numpy, weighted CrossEntropyLoss replacing unweighted version

## Decisions Made

- Per D-04: class_weights = 1/sqrt(n_i) for each class (gentle correction without over-predicting rare hail class)
- Per D-05: CrossEntropyLoss created with weight=class_weights argument
- Must iterate over model.classes (explicit ['heavy_rain', 'hail', 'normal']) not Counter iteration order

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## Next Phase Readiness

- Plan 03-03 can now add LR scheduling (ReduceLROnPlateau) and best model selection by val_f1 using the weighted loss from this plan

---
*Phase: 03-training-infrastructure*
*Completed: 2026-03-30*
