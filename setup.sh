#!/bin/bash
# setup.sh — Download and organize the cloud classification dataset
# Usage: bash setup.sh

set -e

echo "=== Weather Cloud Classification — Setup ==="

# 1. Install dependencies
echo "[1/3] Installing dependencies..."
pip install torch torchvision albumentations scikit-learn seaborn matplotlib pandas pillow kaggle -q

# 2. Download Kaggle dataset
echo "[2/3] Downloading dataset from Kaggle..."
if [ ! -d "data/Multi-class Weather Dataset" ]; then
    kaggle datasets download -d pratik2901/multiclass-weather-dataset -p data --unzip
    echo "    Dataset downloaded."
else
    echo "    Dataset already exists, skipping download."
fi

# 3. Reorganize into train/val/test splits
echo "[3/3] Reorganizing dataset into train/val/test splits..."
python - << 'EOF'
import os, shutil, random
from pathlib import Path

src = Path("data/Multi-class Weather Dataset")
dst = Path("data")
classes = ["Cloudy", "Rain", "Shine", "Sunrise"]

# Clean old splits
for split in ["train", "val", "test"]:
    for cls in classes:
        d = dst / split / cls
        if d.exists():
            shutil.rmtree(d)

for cls in classes:
    all_imgs = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        all_imgs.extend((src / cls).glob(ext))
    random.seed(42)
    random.shuffle(all_imgs)
    n = len(all_imgs)
    train = all_imgs[:int(n*0.7)]
    val = all_imgs[int(n*0.7):int(n*0.85)]
    test = all_imgs[int(n*0.85):]
    for split, imgs in [("train", train), ("val", val), ("test", test)]:
        dst_dir = dst / split / cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy2(img, dst_dir / img.name)
    print(f"  {cls}: train={len(train)}, val={len(val)}, test={len(test)}")

print("Dataset ready!")
for split in ["train", "val", "test"]:
    total = sum(len(list((dst/split/c).glob("*.*"))) for c in classes)
    print(f"  {split}: {total} images")
EOF

echo ""
echo "=== Setup complete! ==="
echo ""
echo "To train the model:"
echo "  PYTHONPATH=. python scripts/train.py --data-dir data --epochs 20 --batch-size 32"
echo ""
echo "To evaluate:"
echo "  PYTHONPATH=. python scripts/evaluate.py --checkpoint models/best_cloud_classifier.pt --data-dir data"
