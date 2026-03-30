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

    best_val_loss = float("inf")
    pathlib.Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        # ---- TRAIN ----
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

        # ---- VALIDATE ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)
        val_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        # Per D-16: Save checkpoint after each epoch
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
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
        checkpoint_path = pathlib.Path(args.checkpoint_dir) / f"checkpoint_epoch_{epoch:03d}.pt"
        torch.save(checkpoint, checkpoint_path)
        print(f"  Saved checkpoint: {checkpoint_path}")

    print("Training complete!")


if __name__ == "__main__":
    main()
