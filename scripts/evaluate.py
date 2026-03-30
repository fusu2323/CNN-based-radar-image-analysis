"""
evaluate.py: Evaluate RadarClassifier on test set.

Loads a model checkpoint and runs full evaluation on the test set,
computing loss, accuracy, and per-class metrics.

Usage:
    python scripts/evaluate.py --checkpoint models/best_radar_classifier.pt --data-dir data
"""

import argparse
import pathlib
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

    # Per-class names matching model.classes order
    class_names = ["heavy_rain", "hail", "normal"]

    # Metrics
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {(sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_preds)):.4f}")
    print(f"\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    print(f"Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))


if __name__ == "__main__":
    main()
