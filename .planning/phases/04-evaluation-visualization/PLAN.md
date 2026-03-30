---
gsd_state_version: 1.0
wave: 1
depends_on: ["03-03"]
files_modified:
  - scripts/train.py
  - scripts/evaluate.py
  - scripts/plot_training_curves.py
autonomous: false
---

# Phase 04: Evaluation & Visualization — Execution Plan

## Overview

Phase 04 produces evaluation metrics and visualizations from the trained Phase 3 checkpoint (`models/best_radar_classifier.pt`). The existing `evaluate.py` already computes classification metrics; Phase 04 extends it with seaborn heatmap and sample predictions, adds CSV logging to `train.py` for training curve analysis, and creates a new `plot_training_curves.py` script.

## Requirements Coverage

| ID | Description | Plan |
|----|-------------|------|
| EVAL-01 | Generate confusion matrix and per-class precision/recall/F1 scores | 04-02 |
| EVAL-02 | Use macro F1 as primary metric | 04-02 |
| EVAL-03 | Generate classification report | 04-02 |
| VIZ-01 | Plot training curves (loss and accuracy per epoch for train/validation) | 04-01, 04-03 |
| VIZ-02 | Visualize confusion matrix as heatmap | 04-02 |
| VIZ-03 | Display sample predictions with radar images | 04-02 |

## must_haves

1. `python scripts/train.py` appends `epoch,train_loss,train_acc,val_loss,val_acc,val_f1` to `results/training_log.csv`
2. `python scripts/evaluate.py --checkpoint models/best_radar_classifier.pt` produces `results/confusion_matrix.png` (seaborn heatmap, raw counts, 150 DPI)
3. `python scripts/evaluate.py --checkpoint models/best_radar_classifier.pt` produces `results/sample_predictions.png` (3x3 grid, 3 samples per class, with predicted label, true label, confidence)
4. `python scripts/plot_training_curves.py` produces `results/training_curves.png` from `results/training_log.csv`
5. `results/` directory created automatically if not present

---

## Task 04-01: Add CSV training log to train.py

**Purpose:** Per D-05, D-06, and VIZ-01, training must append per-epoch metrics including accuracy to `results/training_log.csv` so `plot_training_curves.py` can read it. VIZ-01 requires train_acc and val_acc in the training curves. CSV columns per VIZ-01: `epoch,train_loss,train_acc,val_loss,val_acc,val_f1`. This is a prerequisite for VIZ-01.

**Files touched:** `scripts/train.py`

**read_first:**
- `D:/CNN-based-radar-image-analysis/scripts/train.py` (current state: console-only printing at line 136)
- `D:/CNN-based-radar-image-analysis/.planning/phases/04-evaluation-visualization/04-CONTEXT.md` (D-05, D-06, D-14, D-15, D-16)
- `D:/CNN-based-radar-image-analysis/.planning/phases/04-evaluation-visualization/04-RESEARCH.md` (Pitfall 1: CSV not created)

**acceptance_criteria:**
- [ ] `grep -n "training_log.csv" scripts/train.py` returns at least one match
- [ ] `grep -n "results" scripts/train.py` returns at least one match (results/ directory auto-creation)
- [ ] `grep -n "epoch,train_loss,train_acc,val_loss,val_acc,val_f1" scripts/train.py` returns at least one match (CSV header per VIZ-01)
- [ ] After one epoch of training, `results/training_log.csv` exists with columns: epoch, train_loss, train_acc, val_loss, val_acc, val_f1
- [ ] CSV appends (not overwrites) on subsequent runs

**action:**
In `scripts/train.py`, add the following changes:

1. Add `import csv` near the top of the file (after existing imports around line 16).

2. After the line `pathlib.Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)` (line 98), add:
```python
    # Per D-05: Ensure results/ directory exists for training logs
    pathlib.Path("results").mkdir(parents=True, exist_ok=True)
    csv_path = pathlib.Path("results") / "training_log.csv"
    # Per VIZ-01 (superseding D-06): CSV header includes train_acc and val_acc
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1"])
```

3. Inside the training loop, add accuracy computation and CSV logging. After computing `train_loss` and `val_loss` and `val_f1`, also compute `train_acc` (correct predictions / total in training batch) and `val_acc` (correct predictions / total in validation set). Then replace the print line with:
```python
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f}")

        # Per D-05/VIZ-01: Append epoch metrics to training_log.csv (train_acc, val_acc added per VIZ-01 requirement)
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}", f"{val_loss:.6f}", f"{val_acc:.6f}", f"{val_f1:.6f}"])
```

---

## Task 04-02: Confusion matrix heatmap and sample predictions in evaluate.py

**Purpose:** Per D-01 through D-04 and D-14 through D-19 and D-30 through D-34, extend `evaluate.py` to generate a seaborn confusion matrix heatmap and a 3x3 sample predictions grid as PNG files in `results/`.

**Files touched:** `scripts/evaluate.py`

**read_first:**
- `D:/CNN-based-radar-image-analysis/scripts/evaluate.py` (current state: computes metrics, prints to console, no visualization)
- `D:/CNN-based-radar-image-analysis/models/efficientnet_b0.py` (RadarClassifier.predict_proba(), model.classes, class_to_idx)
- `D:/CNN-based-radar-image-analysis/src/data/dataset.py` (RadarDataset.samples, class_to_idx)
- `D:/CNN-based-radar-image-analysis/.planning/phases/04-evaluation-visualization/04-CONTEXT.md` (D-01 to D-04, D-14 to D-19, D-30 to D-34)
- `D:/CNN-based-radar-image-analysis/.planning/phases/04-evaluation-visualization/04-RESEARCH.md` (Code examples for seaborn heatmap and 3x3 grid)

**acceptance_criteria:**
- [ ] `grep -n "seaborn" scripts/evaluate.py` returns at least one match
- [ ] `grep -n "matplotlib" scripts/evaluate.py` returns at least one match
- [ ] `grep -n "confusion_matrix.png" scripts/evaluate.py` returns at least one match
- [ ] `grep -n "sample_predictions.png" scripts/evaluate.py` returns at least one match
- [ ] `grep -n "results" scripts/evaluate.py` returns at least one match (results/ auto-creation)
- [ ] `grep -n "PIL" scripts/evaluate.py` returns at least one match (Image.open for sample predictions)
- [ ] `grep -n "interpolation.*nearest" scripts/evaluate.py` returns at least one match (radar image anti-aliasing)
- [ ] `grep -n "cmap.*gray" scripts/evaluate.py` returns at least one match (single-channel radar display)
- [ ] After running evaluate.py, `results/confusion_matrix.png` exists (file not empty)
- [ ] After running evaluate.py, `results/sample_predictions.png` exists (file not empty)
- [ ] Confusion matrix heatmap uses class labels `['heavy_rain', 'hail', 'normal']` on both axes
- [ ] Sample predictions grid is 3x3 (3 samples per class, one column per class)
- [ ] Each sample subplot shows: radar image, predicted label, true label, confidence score

**action:**
Apply these changes to `scripts/evaluate.py`:

1. Add new imports after line 16:
```python
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import random
```

2. After line 79 (`print(confusion_matrix(all_labels, all_preds))`), add the full confusion matrix heatmap section:

```python
    # ---- Per D-01 to D-04: Confusion Matrix Heatmap ----
    pathlib.Path("results").mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — Radar Weather Classification")
    plt.tight_layout()
    fig.savefig("results/confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("\nSaved results/confusion_matrix.png")

    # ---- Per D-10 to D-13 and D-30 to D-34: Sample Predictions (3x3 grid) ----
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    fig.suptitle("Sample Predictions — Radar Weather Classification", fontsize=14)

    num_samples_per_class = 3
    for class_idx, class_name in enumerate(model.classes):
        # Get indices for this class in test set
        class_indices = [
            i for i, (_, label) in enumerate(test_dataset.samples) if label == class_idx
        ]
        selected = random.sample(
            class_indices, min(num_samples_per_class, len(class_indices))
        )

        for j, idx in enumerate(selected):
            img_path, true_label = test_dataset.samples[idx]

            # Load raw image for display (before transforms) — single channel
            raw_img = np.array(Image.open(img_path))
            if len(raw_img.shape) == 3:
                raw_img = raw_img[:, :, 0]  # take first channel if RGB

            # Preprocess for model inference
            img_tensor = (
                get_test_transforms(img_size=224)(
                    image=raw_img.astype(np.float32)
                )["image"]
                .unsqueeze(0)
                .to(device)
            )

            # Inference — per D-33: use predict_proba() for confidence scores
            with torch.no_grad():
                proba = model.predict_proba(img_tensor).cpu().numpy()[0]
                pred_idx = np.argmax(proba)
                confidence = proba[pred_idx]

            pred_label = model.classes[pred_idx]

            # Per D-34 and Pitfall 3: use nearest-neighbor interpolation and gray colormap
            axes[j, class_idx].imshow(
                raw_img, cmap="gray", interpolation="nearest"
            )
            axes[j, class_idx].set_title(
                f"Pred: {pred_label}\nTrue: {class_name}\nConf: {confidence:.3f}"
            )
            axes[j, class_idx].axis("off")

    plt.tight_layout()
    fig.savefig("results/sample_predictions.png", dpi=150)
    plt.close(fig)
    print("Saved results/sample_predictions.png")
```

---

## Task 04-03: Create plot_training_curves.py script

**Purpose:** Per D-07 through D-09 and VIZ-01, read `results/training_log.csv` (produced by train.py, which now includes train_acc and val_acc per VIZ-01) and generate `results/training_curves.png` with three subplots: train/val loss on one, train/val accuracy on another, and val_f1 on the third.

**Files created:** `scripts/plot_training_curves.py`

**read_first:**
- `D:/CNN-based-radar-image-analysis/.planning/phases/04-evaluation-visualization/04-CONTEXT.md` (D-07, D-08, D-09)
- `D:/CNN-based-radar-image-analysis/.planning/phases/04-evaluation-visualization/04-RESEARCH.md` (Pattern 2: Training Curves from CSV, code example lines 98-124)
- `D:/CNN-based-radar-image-analysis/scripts/train.py` (to verify CSV columns: epoch,train_loss,train_acc,val_loss,val_acc,val_f1 per VIZ-01)

**acceptance_criteria:**
- [ ] `grep -n "training_log.csv" scripts/plot_training_curves.py` returns at least one match
- [ ] `grep -n "training_curves.png" scripts/plot_training_curves.py` returns at least one match
- [ ] `grep -n "train_loss" scripts/plot_training_curves.py` returns at least one match
- [ ] `grep -n "val_loss" scripts/plot_training_curves.py` returns at least one match
- [ ] `grep -n "train_acc" scripts/plot_training_curves.py` returns at least one match
- [ ] `grep -n "val_acc" scripts/plot_training_curves.py` returns at least one match
- [ ] `grep -n "val_f1" scripts/plot_training_curves.py` returns at least one match
- [ ] `grep -n "subplots" scripts/plot_training_curves.py` returns at least one match
- [ ] `grep -n "grid.*True" scripts/plot_training_curves.py` returns at least one match (grid lines)
- [ ] Running `python scripts/plot_training_curves.py` on a valid training_log.csv produces `results/training_curves.png`
- [ ] Training curves plot has three subplots: left shows train_loss and val_loss vs epoch, middle shows train_acc and val_acc vs epoch, right shows val_f1 vs epoch
- [ ] Plot uses 150 DPI

**action:**
Create a new file `scripts/plot_training_curves.py` with the following content:

```python
"""
plot_training_curves.py: Generate training curves from CSV log.

Reads results/training_log.csv and generates a publication-quality
training curves plot with three subplots: loss (train + val), accuracy (train + val), and macro-F1 (val only).

Usage:
    python scripts/plot_training_curves.py

Requires:
    results/training_log.csv (generated by scripts/train.py)
    Columns: epoch, train_loss, train_acc, val_loss, val_acc, val_f1

Produces:
    results/training_curves.png — 150 DPI, three-subplot layout
"""

import pathlib

import matplotlib.pyplot as plt
import pandas as pd


def main():
    csv_path = pathlib.Path("results") / "training_log.csv"
    output_path = pathlib.Path("results") / "training_curves.png"

    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run training first (scripts/train.py).")
        return

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} epochs from {csv_path}")

    # Per D-08 and VIZ-01: Three subplots — loss on left, accuracy in middle, val_f1 on right
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))

    # Left subplot: train and validation loss
    ax1.plot(df["epoch"], df["train_loss"], "b-", label="Train Loss", linewidth=2)
    ax1.plot(df["epoch"], df["val_loss"], "r-", label="Val Loss", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Middle subplot: train and validation accuracy (per VIZ-01)
    ax2.plot(df["epoch"], df["train_acc"], "b-", label="Train Acc", linewidth=2)
    ax2.plot(df["epoch"], df["val_acc"], "r-", label="Val Acc", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training and Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Right subplot: validation macro F1
    ax3.plot(df["epoch"], df["val_f1"], "g-", label="Val Macro F1", linewidth=2)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Macro F1 Score")
    ax3.set_title("Validation Macro F1 Score")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    # Per D-16: Save at 150 DPI
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
```

---

## Verification Criteria

After executing all tasks, the following must be true:

### CSV Logging (04-01)
- `results/training_log.csv` exists after running `python scripts/train.py --epochs 1`
- CSV has columns: epoch, train_loss, train_acc, val_loss, val_acc, val_f1 (per VIZ-01)
- Running training a second time appends (not overwrites) rows

### Confusion Matrix Heatmap (04-02, EVAL-01, EVAL-02, VIZ-02)
- `results/confusion_matrix.png` exists and is non-empty after running evaluate.py
- Heatmap uses `['heavy_rain', 'hail', 'normal']` as axis labels
- Each cell annotated with raw integer count (not percentage)
- File at 150 DPI

### Classification Report (04-02, EVAL-03)
- Console output includes `classification_report` with per-class precision/recall/f1
- Macro F1 is printed and highlighted as primary metric

### Sample Predictions (04-02, VIZ-03)
- `results/sample_predictions.png` exists and is non-empty after running evaluate.py
- Grid is 3x3 (3 rows for samples, 3 columns for classes: heavy_rain, hail, normal)
- Each subplot shows radar image + predicted label + true label + confidence score
- Radar images displayed with gray colormap and nearest-neighbor interpolation

### Training Curves (04-03, VIZ-01)
- `results/training_curves.png` exists after running `python scripts/plot_training_curves.py`
- Left subplot shows train_loss and val_loss curves
- Middle subplot shows train_acc and val_acc curves (added per VIZ-01)
- Right subplot shows val_f1 curve
- File at 150 DPI

### results/ Directory
- `results/` directory created automatically by both train.py and evaluate.py
- No manual directory creation required before running any script
