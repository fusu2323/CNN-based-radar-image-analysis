"""
evaluate.py: Evaluate CloudClassifier on test set.

Loads a model checkpoint and runs full evaluation on the test set,
computing loss, accuracy, and per-class metrics.
Generates a seaborn confusion matrix heatmap and sample predictions grid.

Usage:
    python scripts/evaluate.py --checkpoint models/best_cloud_classifier.pt --data-dir data
"""

import argparse
import pathlib
import random

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
from sklearn.metrics import classification_report, confusion_matrix

from models import RadarClassifier
from src.data.dataset import RadarDataset
from src.data.transforms import get_test_transforms


def main():
    parser = argparse.ArgumentParser(description="Evaluate RadarClassifier")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
    if "best_f1" in checkpoint:
        print(f"Checkpoint best_f1: {checkpoint['best_f1']:.4f}")

    # Create model and load state
    model = RadarClassifier(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Create test dataset
    test_dataset = RadarDataset(
        root_dir=str(pathlib.Path(args.data_dir) / "test"),
        transform=get_test_transforms(img_size=224),
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Test samples: {len(test_dataset)}")

    # Evaluate
    criterion = CrossEntropyLoss()
    test_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            test_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_loss /= len(test_loader.dataset)

    # Per-class names matching model.classes order: Cloudy, Rain, Shine, Sunrise
    class_names = ["Cloudy", "Rain", "Shine", "Sunrise"]

    # Metrics
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {(sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_preds)):.4f}")
    print(f"\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    print(f"Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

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
    ax.set_title("Confusion Matrix — Cloud Weather Classification")
    plt.tight_layout()
    fig.savefig("results/confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("\nSaved results/confusion_matrix.png")

    # ---- Sample Predictions (4x3 grid: 4 classes, 3 samples each, one column per class) ----
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle("Sample Predictions — Cloud Weather Classification", fontsize=14)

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

            # Load raw image for display (before transforms) — RGB cloud photos
            raw_img = np.array(Image.open(img_path).convert("RGB"))

            # Preprocess for model inference: resize, convert to tensor, ImageNet normalize
            from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD
            transform = get_test_transforms(img_size=224)
            img_tensor = transform(image=raw_img)["image"].clone().float().div_(255.0)  # CHW, [0,1]
            # ImageNet normalization
            for t, m, s in zip(img_tensor, IMAGENET_MEAN, IMAGENET_STD):
                t.sub_(m).div_(s)
            img_tensor = img_tensor.unsqueeze(0).to(device)  # add batch dim

            # Inference — per D-33: use predict_proba() for confidence scores
            with torch.no_grad():
                proba = model.predict_proba(img_tensor).cpu().numpy()[0]
                pred_idx = np.argmax(proba)
                confidence = proba[pred_idx]

            pred_label = model.classes[pred_idx]

            # Display RGB cloud image
            axes[j, class_idx].imshow(raw_img)
            axes[j, class_idx].set_title(
                f"Pred: {pred_label}\nTrue: {class_name}\nConf: {confidence:.3f}"
            )
            axes[j, class_idx].axis("off")

    plt.tight_layout()
    fig.savefig("results/sample_predictions.png", dpi=150)
    plt.close(fig)
    print("Saved results/sample_predictions.png")


if __name__ == "__main__":
    main()
