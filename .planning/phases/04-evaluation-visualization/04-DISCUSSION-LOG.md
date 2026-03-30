# Phase 4: Evaluation & Visualization - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-03-30
**Phase:** 04-evaluation-visualization
**Areas discussed:** Confusion matrix heatmap, training curves, sample predictions, output medium

---

## Confusion Matrix Heatmap

| Option | Description | Selected |
|--------|-------------|----------|
| seaborn heatmap | Clean, annotated cells, class labels on axes, one-line call — seaborn is already in stack | ✓ |
| matplotlib imshow + annotations | More control, no seaborn dependency, slightly more code | |
| Both | seaborn as primary, matplotlib fallback | |

**User's choice:** seaborn heatmap
**Notes:** seaborn is already in the project stack (CLAUDE.md), cleaner API for annotated heatmaps

---

## Training Curves

| Option | Description | Selected |
|--------|-------------|----------|
| Append to CSV each epoch, plot with matplotlib after training | Simple: train.py appends {epoch,train_loss,val_loss,val_f1} to results/training_log.csv, separate script plots it | ✓ |
| Log to JSON each epoch, matplotlib after | Similar to CSV but structured JSON for easier parsing | |
| Separate post-training script reads checkpoint | Extracts metrics from saved checkpoints and plots — no logging changes needed during training | |

**User's choice:** CSV logging per epoch + matplotlib post-training
**Notes:** Simple approach, keeps training loop unchanged, separate visualization script

---

## Sample Predictions

| Option | Description | Selected |
|--------|-------------|----------|
| 3 random samples per class (9 total) | Shows model behavior across all classes — one correct + one incorrect per class if available | ✓ |
| 3 most confident correct + 3 most confident incorrect | Best and worst predictions, interesting for error analysis | |
| 2 random samples per class (6 total) | Fewer images, faster to generate | |

**User's choice:** 3 random samples per class (9 total)
**Notes:** Balanced coverage across all three classes

---

## Output Medium

| Option | Description | Selected |
|--------|-------------|----------|
| Save to results/ directory | results/confusion_matrix.png, results/training_curves.png, results/sample_predictions.png — easy to include in course report | ✓ |
| Save to outputs/ directory | Same pattern with outputs/ prefix | |
| Interactive display (plt.show) | Display only, no file saved — not recommended for course project | |

**User's choice:** Save to results/ directory
**Notes:** Course report-friendly — easy to find and include in documentation

---

## Deferred Ideas

None — discussion stayed within phase scope.

---
