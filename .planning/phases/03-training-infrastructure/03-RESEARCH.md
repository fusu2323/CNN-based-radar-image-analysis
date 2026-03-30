# Phase 3: Training Infrastructure - Research

**Researched:** 2026-03-30
**Domain:** PyTorch training loop, class imbalance handling, learning rate scheduling, model checkpointing
**Confidence:** HIGH

## Summary

Phase 3 builds the training infrastructure on top of the Phase 2 model (EfficientNet-B0 + MLP head) and Phase 1 data pipeline (RadarDataset, DataLoaders). All decisions are locked in 03-CONTEXT.md: AdamW with differential LR (backbone 1e-5, head 1e-3), ReduceLROnPlateau on val_f1 with patience=3, sqrt-inverse-frequency class weights for CrossEntropyLoss, and best-model checkpointing by val_f1. The deliverables are `train.py` and `evaluate.py` scripts in `scripts/`.

**Primary recommendation:** Implement train.py following the locked LR scheduler and class weight strategy exactly; use sklearn.metrics.f1_score with average='macro' as the scalar for both ReduceLROnPlateau and best-model selection.

## User Constraints (from CONTEXT.md)

### Locked Decisions

- **D-01 to D-03:** ReduceLROnPlateau scheduler, monitor val_f1 (not loss), factor=0.5, patience=3, min_lr=1e-6
- **D-04 to D-06:** Class weights = 1/sqrt(n_i) applied to CrossEntropyLoss
- **D-07 to D-09:** AdamW optimizer, betas=(0.9, 0.999), weight_decay=1e-4
- **D-10 to D-12:** Differential LRs: backbone=1e-5, MLP head=1e-3; use param groups
- **D-13 to D-15:** Fixed epochs with early stopping on val_f1 plateau; validate each epoch
- **D-16 to D-17:** Full checkpoint state: epoch, model/optimizer/scheduler state dicts, best_f1, config; path: `models/best_radar_classifier.pt`
- **D-18 to D-19:** train.py and evaluate.py scripts

### Claude's Discretion

- Exact batch size (default 32)
- Gradient clipping
- DataLoader num_workers
- Logging format

### Deferred Ideas (OUT OF SCOPE)

- Early stopping patience (TRAIN-01/TRAIN-03 boundary)
- Exact number of epochs
- TensorBoard logging

## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| TRAIN-01 | Training loop with loss tracking, validation monitoring, checkpointing | PyTorch standard training loop pattern, ReduceLROnPlateau, checkpointing |
| TRAIN-02 | Weighted loss for class imbalance (hail rare) | D-04: sqrt inverse frequency weights with nn.CrossEntropyLoss(weight=...) |
| TRAIN-03 | LR scheduling (ReduceLROnPlateau or CosineAnnealing) | D-01: ReduceLROnPlateau on val_f1, factor=0.5, patience=3, min_lr=1e-6 |
| TRAIN-04 | Best model by validation macro-F1 | D-15/D-16: sklearn.metrics.f1_score(average='macro'), checkpoint on best_f1 |
| STRUCT-03 | Provide train.py and evaluate.py scripts | scripts/train.py, scripts/evaluate.py |

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| PyTorch | 2.11.0 | Training loop, optimizer, scheduler | CLAUDE.md recommended; dynamic graph, excellent debugging |
| AdamW | torch.optim.AdamW | Optimizer with decoupled weight decay | D-07 locked; standard for fine-tuning |
| ReduceLROnPlateau | torch.optim.lr_scheduler.ReduceLROnPlateau | LR scheduling | D-01 locked |
| CrossEntropyLoss | torch.nn.CrossEntropyLoss | Loss with class weights | D-05 locked |
| sklearn.metrics.f1_score | scikit-learn 1.8.0 | Macro F1 computation | Required for val_f1 metric |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| torch.utils.data.DataLoader | (part of torch) | Batching and loading | Always |
| collections.OrderedDict | stdlib | Per-layer LR param groups | Differential LR setup |
| pathlib.Path | stdlib | Checkpoint path management | Always |
| torch.save / torch.load | torch | Serialization | Checkpointing |

**Installation:**
No new packages required beyond existing requirements.txt.

## Architecture Patterns

### Recommended Project Structure
```
scripts/
├── train.py          # Training loop with all locked decisions
└── evaluate.py       # Loads best checkpoint, runs full evaluation

models/
├── __init__.py
├── efficientnet_b0.py   # RadarClassifier (already exists)
└── best_radar_classifier.pt  # Saved checkpoint (generated)

src/
└── data/
    ├── __init__.py
    ├── dataset.py    # RadarDataset (already exists)
    └── transforms.py # get_train/val/test_transforms (already exists)
```

### Pattern 1: Differential Learning Rates with AdamW

**What:** Set different learning rates for backbone vs. head using param groups.
**When to use:** Always when fine-tuning pretrained models.
**Example:**
```python
# Source: D-10, D-12
optimizer = torch.optim.AdamW([
    {'params': model.backbone.parameters(), 'lr': 1e-5},
    {'params': model.head.parameters(), 'lr': 1e-3},
], weight_decay=1e-4)
```
**Key insight:** Backbone pretrained features should update slowly; head learns from scratch and needs faster adaptation.

### Pattern 2: ReduceLROnPlateau on Macro F1

**What:** Scheduler reduces LR when validation macro-F1 stops improving.
**When to use:** When the optimization target is a metric (not loss).
**Example:**
```python
# Source: D-01, D-02, D-03
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',           # Maximize val_f1 (D-02)
    factor=0.5,            # Halve LR on plateau
    patience=3,            # Wait 3 epochs
    min_lr=1e-6,
    verbose=True
)
# After each epoch:
scheduler.step(val_f1)
```
**Key insight:** `mode='max'` because F1 is a "higher is better" metric. sklearn f1_score returns a scalar directly.

### Pattern 3: Sqrt-Inverse-Frequency Class Weights

**What:** Compute class weights as 1/sqrt(n_i) to handle imbalance gently.
**When to use:** When rare class (hail) needs boosting without over-correcting.
**Example:**
```python
# Source: D-04, D-05
from collections import Counter
import numpy as np

class_counts = Counter([label for _, label in train_dataset.samples])
# class_counts e.g.: {'heavy_rain': 1000, 'hail': 100, 'normal': 2000}
total = sum(class_counts.values())
class_weights = []
for cls in ['heavy_rain', 'hail', 'normal']:  # Must match class order
    weight = 1.0 / np.sqrt(class_counts[cls])
    class_weights.append(weight)
class_weights = torch.tensor(class_weights, dtype=torch.float32)
criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
```
**Key insight:** sqrt is gentler than full inverse frequency; avoids drowning the model in hail predictions.

### Pattern 4: Full Checkpoint State

**What:** Save complete training state for resumable training.
**When to use:** Every checkpoint save.
**Example:**
```python
# Source: D-16, D-17
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'best_f1': best_f1,
    'config': {
        'classes': model.classes,
        'backbone_lr': 1e-5,
        'head_lr': 1e-3,
        'weight_decay': 1e-4,
    }
}
torch.save(checkpoint, 'models/best_radar_classifier.pt')
```
**Key insight:** Full state enables resuming training from any point, not just inference.

### Pattern 5: Best Model Selection by Val Macro-F1

**What:** Track best validation macro-F1 across epochs, overwrite checkpoint only when improved.
**When to use:** Every epoch during training.
**Example:**
```python
# Source: D-15, D-16
from sklearn.metrics import f1_score

# In validation loop:
all_preds = []
all_labels = []
with torch.no_grad():
    for images, labels in val_loader:
        logits = model(images)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

val_f1 = f1_score(all_labels, all_preds, average='macro')
scheduler.step(val_f1)  # D-02: monitor val_f1

if val_f1 > best_f1:
    best_f1 = val_f1
    torch.save(checkpoint, 'models/best_radar_classifier.pt')
```
**Key insight:** Macro F1 (not accuracy) ensures rare hail class drives model selection.

### Anti-Patterns to Avoid

- **Training on accuracy instead of macro F1:** Class imbalance means accuracy can be dominated by the majority class. D-02 locks val_f1 as the selection criterion.
- **Using full inverse frequency for class weights:** Over-corrects; hail would dominate predictions. D-04 specifies sqrt to be gentle.
- **Freezing backbone during fine-tuning:** D-04 in Phase 2 locked full fine-tuning; the model was designed expecting all layers to train.
- **Applying ImageNet normalization to radar images:** dBZ [0,1] normalization is already applied in RadarDataset; applying ImageNet stats would destroy physical meaning (D-09 in Phase 2).

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| LR scheduling | Custom plateau detection | ReduceLROnPlateau | Handles edge cases (nan, exact patience counting) |
| Macro F1 computation | Custom averaging | sklearn.metrics.f1_score(average='macro') | Correct handling of zero division, multi-class |
| Model serialization | Pickle or manual dict | torch.save/torch.load with full state dict | Handles torch internals, device placement |
| Class weight computation | Hardcoded values | Compute from dataset Counter | Must match actual class distribution |
| Checkpoint format | Partial save | Full state dict (D-16) | Enables training resumption |

## Common Pitfalls

### Pitfall 1: ReduceLROnPlateau mode='min' vs 'max' confusion
**What goes wrong:** Scheduler reduces LR when metric stops improving, but direction depends on whether metric is loss (minimize) or F1 (maximize).
**Why it happens:** ReduceLROnPlateau defaults to mode='min'; forgetting to set mode='max' causes it to maximize val_f1 (wrong).
**How to avoid:** Explicitly set `mode='max'` per D-02. The scheduler step takes the raw metric value.
**Warning signs:** LR drops to min_lr immediately in first epoch.

### Pitfall 2: class_weights tensor device mismatch
**What goes wrong:** class_weights on CPU but model/data on GPU causes runtime error.
**Why it happens:** Creating class_weights from numpy arrays without moving to device.
**How to avoid:** Explicitly move class_weights to same device as model: `class_weights = class_weights.to(device)`.
**Warning signs:** RuntimeError about device/batch dimension mismatch at loss computation.

### Pitfall 3: Wrong class order in weight tensor
**What goes wrong:** Weights assigned to wrong classes because weight array doesn't match class_to_idx order.
**Why it happens:** Dataset class order is ['heavy_rain', 'hail', 'normal']; weight array must follow this same order.
**How to avoid:** Explicitly iterate over `model.classes` (or ['heavy_rain', 'hail', 'normal']) when constructing weight array, not arbitrary iteration of Counter.
**Warning signs:** Hail F1 extremely high or zero after training; model biased toward wrong class.

### Pitfall 4: ReduceLROnPlateau step called with wrong value
**What goes wrong:** Scheduler sees loss value instead of F1 (or vice versa) because the scalar passed doesn't match mode.
**Why it happens:** When computing both val_loss and val_f1 in same epoch, accidentally passing loss to scheduler instead of f1.
**How to avoid:** Use named variables and pass val_f1 explicitly to scheduler.step(val_f1).
**Warning signs:** LR drops immediately; training slows down despite improving F1.

### Pitfall 5: Dataloader returning dict instead of tuple
**What goes wrong:** RadarDataset returns `(image, label)` tuples but code expects `{'image': ..., 'label': ...}`.
**Why it happens:** Confusing with albumentations transform API that returns dicts.
**How to avoid:** RadarDataset.__getitem__ returns `(image, label)` tuple per Phase 1 implementation.
**Warning signs:** Unpacking error in training loop: `images, labels = batch` fails.

## Code Examples

### Complete Training Loop Skeleton (D-13 to D-15)

```python
# Source: D-13, D-14, D-15 + standard PyTorch pattern
import torch
from sklearn.metrics import f1_score
from models import RadarClassifier
from src.data.dataset import RadarDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = RadarClassifier(pretrained=True).to(device)

# D-07, D-08: AdamW with differential LR (D-10, D-12)
optimizer = torch.optim.AdamW([
    {'params': model.backbone.parameters(), 'lr': 1e-5},
    {'params': model.head.parameters(), 'lr': 1e-3},
], weight_decay=1e-4)

# D-01, D-02, D-03: ReduceLROnPlateau
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=3, min_lr=1e-6, verbose=True
)

# D-04, D-05: Class weights (compute from train_dataset)
# ... compute class_weights from Counter ...
criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))

best_f1 = 0.0
num_epochs = 20  # D-13: exact number deferred

for epoch in range(num_epochs):
    # TRAIN
    model.train()
    train_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * images.size(0)
    train_loss /= len(train_loader.dataset)

    # VALIDATE
    model.eval()
    all_preds, all_labels = [], []
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            val_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    val_loss /= len(val_loader.dataset)
    val_f1 = f1_score(all_labels, all_preds, average='macro')

    # D-01: scheduler step on val_f1
    scheduler.step(val_f1)

    # D-15, D-16: best model checkpoint
    if val_f1 > best_f1:
        best_f1 = val_f1
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_f1': best_f1,
            'config': {'classes': model.classes, ...}
        }
        torch.save(checkpoint, 'models/best_radar_classifier.pt')

    print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_f1={val_f1:.4f}")
```

### Loading Best Checkpoint (for evaluate.py)

```python
# Source: D-16, D-17
checkpoint = torch.load('models/best_radar_classifier.pt', weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
start_epoch = checkpoint['epoch'] + 1
best_f1 = checkpoint['best_f1']
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Accuracy as model selection metric | Macro F1 as model selection metric | D-02 (Phase 3 context) | Rare hail class properly influences model choice |
| Equal LR for all layers | Differential LR (backbone 100x lower) | D-10 (Phase 3 context) | Preserves pretrained features while head learns |
| Inverse class frequency weights | sqrt inverse frequency weights | D-04 (Phase 3 context) | Gentle correction prevents hail over-prediction |

**Deprecated/outdated:**
- ReduceLROnPlateau with mode='min' when monitoring F1: must use mode='max'
- Frozen backbone fine-tuning: Phase 2 locked full fine-tuning

## Open Questions

1. **Exact number of epochs (D-13 deferred)**
   - What we know: D-13 says "fixed number of epochs (e.g., 20-30) with early stopping based on val_f1 plateau"
   - What's unclear: Actual number needs experimentation; may depend on dataset size
   - Recommendation: Plan for 20 epochs with early stopping; document as tunable hyperparameter

2. **DataLoader num_workers (Claude discretion)**
   - What we know: Phase 1 used batch_size=32
   - What's unclear: Optimal num_workers depends on CPU cores and I/O speed
   - Recommendation: Default to 0 for simplicity; document as CLI argument

3. **Gradient clipping (Claude discretion)**
   - What we know: Not mentioned in locked decisions
   - What's unclear: Whether needed for stability with this architecture/dataset
   - Recommendation: Omit initially; add only if NaN losses observed

## Environment Availability

Step 2.6: SKIPPED (no external dependencies beyond project code; all dependencies are Python packages already in requirements.txt)

## Sources

### Primary (HIGH confidence)
- PyTorch ReduceLROnPlateau documentation — https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html
- PyTorch AdamW documentation — https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- sklearn.metrics.f1_score — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
- RadarClassifier (models/efficientnet_b0.py) — class order, logits output, predict methods
- RadarDataset (src/data/dataset.py) — class_to_idx mapping, return format
- 03-CONTEXT.md — all locked decisions D-01 to D-19

### Secondary (MEDIUM confidence)
- Standard PyTorch training loop patterns — widely documented, consistent across tutorials

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — all libraries specified in CLAUDE.md and locked decisions
- Architecture: HIGH — all patterns directly specified in CONTEXT.md decisions
- Pitfalls: HIGH — all pitfalls identified from locked decision edge cases

**Research date:** 2026-03-30
**Valid until:** 2026-04-29 (30 days; PyTorch scheduler and sklearn APIs are stable)
