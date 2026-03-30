# Phase 1: Data Pipeline Foundation - Context

**Gathered:** 2026-03-30
**Status:** Ready for planning

<domain>
## Phase Boundary

Build the data loading, preprocessing, and augmentation pipeline for radar images. Deliver PyTorch DataLoaders for train/val/test with correct normalization and physics-preserving augmentation. This is the foundation for all subsequent phases.

</domain>

<decisions>
## Implementation Decisions

### Data Format
- **D-01:** Standard image formats (PNG/JPG) expected for course dataset — use PIL/OpenCV for loading
- **D-02:** Radar reflectivity values (dBZ) normalized to [0,1] range: clip -30 to 80 dBZ, then scale linearly

### Data Loading
- **D-03:** Use PyTorch DataLoader with `batch_size=32` (standard batch size for course project GPU training)
- **D-04:** Dataset loads from directory structure: `data/train/{heavy_rain,hail,normal}/` and `data/test/{heavy_rain,hail,normal}/`
- **D-05:** Stratified split maintained within temporal ordering to preserve class balance

### Train/Val/Test Split
- **D-06:** Split ratio: 70% train, 15% validation, 15% test (standard academic split)
- **D-07:** Temporal ordering preserved — images from same time period kept together (prevent data leakage)

### Augmentation Pipeline
- **D-08:** Use albumentations library (faster than torchvision, better for radar)
- **D-09:** Allowed transforms: horizontal flip, vertical flip (90° rotations only — preserves storm orientation physics)
- **D-10:** Brightness adjustment: small jitter (±10%) to simulate radar sensitivity variations
- **D-11:** No rotation beyond 90° — 180°/270° rotations create physically impossible storm configurations

### Project Structure
- **D-12:** Create `data/`, `models/`, `scripts/`, `notebooks/` directories
- **D-13:** `requirements.txt` with pinned: torch, torchvision, albumentations, numpy, pandas, opencv-python, matplotlib, seaborn, scikit-learn

### Claude's Discretion
- Exact image resize dimensions (standard 224x224 for pretrained models)
- Number of worker processes for DataLoader
- How to compute class weights for imbalanced dataset (deferred to Phase 3)
</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

- `.planning/ROADMAP.md` §Phase 1 — Success criteria, plan structure
- `.planning/REQUIREMENTS.md` §Data Pipeline — DATA-01, DATA-02, DATA-03, AUG-01, AUG-02, STRUCT-01, STRUCT-02
- `.planning/research/STACK.md` — PyTorch, albumentations stack choices
- `.planning/research/PITFALLS.md` — dBZ scale handling, temporal split, augmentation physics warnings
- `.planning/research/SUMMARY.md` — Build order: Data Pipeline first

No external specs — requirements fully captured in decisions above.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- None yet — greenfield project

### Established Patterns
- Standard PyTorch DataLoader pattern with Dataset class
- albumentations Compose pipeline pattern

### Integration Points
- Phase 2 (Model) consumes DataLoaders from Phase 1
- Phase 3 (Training) consumes Phase 2 model + Phase 1 data pipeline
</code_context>

<specifics>
## Specific Ideas

No specific references from user — course project with standard approach.

</specifics>

<deferred>
## Deferred Ideas

- MixUp/CutOut augmentation — Phase 2+ (not in scope for Phase 1)
- Class weight computation — Phase 3 Training (deferred until class distribution known)

None — discussion stayed within phase scope.

</deferred>

---
*Phase: 01-data-pipeline-foundation*
*Context gathered: 2026-03-30*
