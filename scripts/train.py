"""
train.py: Training loop for RadarClassifier.

Per D-13: Train for fixed number of epochs with per-epoch validation.
Per D-14: Validate at end of each epoch -- track train_loss, val_loss per epoch.
Per D-16: Save full checkpoint: epoch, model_state_dict, optimizer_state_dict, config.

Usage:
    python scripts/train.py --data-dir data --epochs 20 --batch-size 32
"""

import argparse
import pathlib
import torch
from collections import Counter
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import f1_score
import csv

from models import RadarClassifier
from src.data.dataset import RadarDataset
from src.data.transforms import get_train_transforms, get_val_transforms


def main():
    parser = argparse.ArgumentParser(description="Train RadarClassifier")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (for head)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--checkpoint-dir", type=str, default="models", help="Directory to save checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create datasets
    # Per Phase 1: data/{train,val,test}/{class_name}/*.png|jpg
    train_dataset = RadarDataset(
        root_dir=str(pathlib.Path(args.data_dir) / "train"),
        transform=get_train_transforms(img_size=224),
    )
    val_dataset = RadarDataset(
        root_dir=str(pathlib.Path(args.data_dir) / "val"),
        transform=get_val_transforms(img_size=224),
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Create model
    model = RadarClassifier(pretrained=True).to(device)

    # Per D-07, D-08: AdamW optimizer
    # Per D-10, D-12: Differential learning rates via param groups
    optimizer = AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-5},   # backbone: 100x lower
        {"params": model.head.parameters(), "lr": args.lr},  # head: args.lr
    ], weight_decay=args.weight_decay)

    # Per D-04: Compute sqrt inverse frequency class weights
    # class_counts keyed by label index (0=heavy_rain, 1=hail, 2=normal)
    class_counts = Counter([label for _, label in train_dataset.samples])
    print(f"Class counts: {dict(class_counts)}")

    # Per D-04: weight_i = 1 / sqrt(n_i) for each class
    # Per D-05: Must follow model.classes order to assign correct weights
    class_weights = []
    for cls in model.classes:  # ['heavy_rain', 'hail', 'normal'] - explicit order
        count = class_counts[model.class_to_idx[cls]]
        weight = 1.0 / np.sqrt(count)
        class_weights.append(weight)

    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Class weights: {dict(zip(model.classes, class_weights.cpu().tolist()))}")

    # Per D-05: Apply weights to CrossEntropyLoss
    criterion = CrossEntropyLoss(weight=class_weights)

    # Per D-01, D-02, D-03: ReduceLROnPlateau scheduler
    # Monitors val_f1 (not loss), mode='max' (higher is better)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',           # D-02: maximize val_f1
        factor=0.5,            # D-03: halve LR on plateau
        patience=3,            # D-03: wait 3 epochs before reducing
        min_lr=1e-6,           # D-03: minimum learning rate
        verbose=True
    )

    best_f1 = 0.0
    pathlib.Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Per D-05: Ensure results/ directory exists for training logs
    pathlib.Path("results").mkdir(parents=True, exist_ok=True)
    csv_path = pathlib.Path("results") / "training_log.csv"
    # Per VIZ-01 (superseding D-06): CSV header includes train_acc and val_acc
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1"])

    for epoch in range(args.epochs):
        # ---- TRAIN ----
        model.train()
        train_loss = 0.0
        train_correct = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == labels).sum().item()
        train_loss /= len(train_loader.dataset)
        train_acc = train_correct / len(train_loader.dataset)

        # ---- VALIDATE ----
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_preds = []
        val_labels_list = []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == labels).sum().item()
                val_preds.extend(preds.cpu().numpy())
                val_labels_list.extend(labels.cpu().numpy())
        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)

        # Per D-02: val_f1 is macro F1 score, used for scheduler and model selection
        val_f1 = f1_score(val_labels_list, val_preds, average='macro')

        # Per D-01: Step scheduler with val_f1 (not val_loss)
        scheduler.step(val_f1)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f}")

        # Per D-05/VIZ-01: Append epoch metrics to training_log.csv (train_acc, val_acc added per VIZ-01 requirement)
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}", f"{val_loss:.6f}", f"{val_acc:.6f}", f"{val_f1:.6f}"])

        # Per D-15: Best model checkpoint based on highest val_f1 (not accuracy)
        if val_f1 > best_f1:
            best_f1 = val_f1
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),  # D-16: full state
                "best_f1": best_f1,  # D-15: track best macro-F1
                "train_loss": train_loss,
                "val_loss": val_loss,
                "config": {
                    "classes": model.classes,
                    "backbone_lr": 1e-5,
                    "head_lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "batch_size": args.batch_size,
                }
            }
            checkpoint_path = pathlib.Path(args.checkpoint_dir) / "best_cloud_classifier.pt"
            torch.save(checkpoint, checkpoint_path)
            print(f"  New best model! val_f1={best_f1:.4f} (saved to {checkpoint_path})")

    print("Training complete!")


if __name__ == "__main__":
    main()
