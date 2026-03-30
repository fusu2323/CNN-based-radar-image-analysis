# Phase 1: Data Pipeline Foundation - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-03-30
**Phase:** 01-data-pipeline-foundation
**Mode:** auto (assumptions)

## Auto-Resolved Decisions

[auto] All gray areas auto-resolved with recommended defaults from research/roadmap.

### Data Format
- Selected: Standard PNG/JPG images with dBZ normalization (clip -30 to 80 dBZ → [0,1])
- Rationale: Course project standard, aligns with research findings on dBZ scale preservation

### Train/Val/Test Split
- Selected: 70/15/15 with temporal ordering
- Rationale: Standard academic split, temporal ordering prevents data leakage (critical for weather data)

### Augmentation Pipeline
- Selected: albumentations with horizontal flip, vertical flip, brightness jitter (±10%)
- Rationale: Physics-preserving (only 90° rotations), faster than torchvision, aligns with PITFALLS.md warnings

### Project Structure
- Selected: data/, models/, scripts/, notebooks/ directories + requirements.txt
- Rationale: Modular organization from project template

## Prior Decisions Applied

From `.planning/STATE.md` Accumulated Context:
- Temporal split (not random) — prevents data leakage from same storm systems ✓
- dBZ normalization clips -30 to 80 dBZ, scales to [0,1] ✓
- Augmentation limited to horizontal flip and 90-degree rotations only ✓

## Notes

Phase 1 is infrastructure-focused with minimal gray areas requiring discussion — most decisions were already captured in roadmap, research, and project initialization.
