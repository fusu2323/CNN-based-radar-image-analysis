"""
Verify DataLoader pipeline for radar image classification.

Validates that the DataLoaders are correctly configured with proper
shapes, dtypes, and value ranges after dBZ normalization.

Usage:
    python scripts/verify_pipeline.py
"""

import sys
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader

# Add project root to path to import RadarDataset
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import RadarDataset


def verify_dataloaders(
    data_dir: str = "data",
    batch_size: int = 32,
    classes=None,
) -> bool:
    """
    Verify train/val/test DataLoaders are correctly configured.

    Args:
        data_dir: Root data directory
        batch_size: Batch size for DataLoader
        classes: List of class names

    Returns:
        True if all verifications pass, False otherwise
    """
    if classes is None:
        classes = ["heavy_rain", "hail", "normal"]

    splits = {
        "train": Path(data_dir) / "train",
        "val": Path(data_dir) / "val",
        "test": Path(data_dir) / "test",
    }

    all_passed = True
    all_stats = {}

    print("\n" + "=" * 70)
    print("DATA LOADER VERIFICATION")
    print("=" * 70)

    for split_name, split_path in splits.items():
        print(f"\n--- {split_name.upper()} Split ---")

        if not split_path.exists():
            print(f"  WARNING: {split_path} does not exist")
            continue

        # Create dataset
        dataset = RadarDataset(
            root_dir=str(split_path),
            classes=classes,
            transform=None,
        )

        if len(dataset) == 0:
            print(f"  WARNING: No samples found in {split_path}")
            continue

        # Create DataLoader
        drop_last = (split_name == "train")
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=0,
            drop_last=drop_last,
        )

        # Get first batch
        try:
            images, labels = next(iter(dataloader))
        except StopIteration:
            print(f"  ERROR: Could not get batch from {split_name} DataLoader")
            all_passed = False
            continue

        # Verify shape
        expected_dims = 4  # (B, C, H, W)
        actual_dims = len(images.shape)
        shape_ok = actual_dims == expected_dims

        # Check channel dimension is 1 (single-channel radar)
        channel_ok = images.shape[1] == 1

        # Check spatial dimensions
        spatial_ok = images.shape[2] == 224 and images.shape[3] == 224

        # Verify values in [0, 1] range after dBZ normalization
        min_val = images.min().item()
        max_val = images.max().item()
        range_ok = 0.0 <= min_val <= 1.0 and 0.0 <= max_val <= 1.0

        # Verify dtype is float32
        dtype_ok = images.dtype == torch.float32

        # Compute class distribution
        label_counts = Counter(labels.tolist())

        # Print statistics
        print(f"  Samples: {len(dataset)}")
        print(f"  Batch shape: {tuple(images.shape)}")
        print(f"  Dtype: {images.dtype}")
        print(f"  Value range: [{min_val:.4f}, {max_val:.4f}]")
        print(f"  Class distribution: {dict(label_counts)}")

        # Store for summary
        all_stats[split_name] = {
            "samples": len(dataset),
            "batch_shape": tuple(images.shape),
            "min": min_val,
            "max": max_val,
            "class_dist": dict(label_counts),
        }

        # Verification checks
        checks = [
            ("Dimensions (B,C,H,W)", shape_ok),
            ("Channel dimension == 1", channel_ok),
            ("Spatial dimensions 224x224", spatial_ok),
            ("Values in [0, 1] range", range_ok),
            ("dtype == float32", dtype_ok),
        ]

        print(f"\n  Verification checks:")
        for check_name, passed in checks:
            status = "PASS" if passed else "FAIL"
            print(f"    [{status}] {check_name}")

        if not all(passed for _, passed in checks):
            all_passed = False

        # Check all 3 classes present
        missing_classes = set(range(len(classes))) - set(label_counts.keys())
        if missing_classes:
            print(f"  WARNING: Missing classes in {split_name}: {missing_classes}")
            all_passed = False

    # Print overall summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    if all_stats:
        print(f"\n{'Split':<10} {'Samples':>8} {'Shape':>20} {'Range':>15} {'Classes'}")
        print("-" * 70)

        for split_name in ["train", "val", "test"]:
            if split_name in all_stats:
                stats = all_stats[split_name]
                shape_str = str(stats["batch_shape"])
                range_str = f"[{stats['min']:.3f}, {stats['max']:.3f}]"
                classes_str = str(stats["class_dist"])
                print(f"{split_name:<10} {stats['samples']:>8} {shape_str:>20} {range_str:>15} {classes_str}")

    print("\n" + "=" * 70)
    if all_passed:
        print("RESULT: All verifications PASSED")
    else:
        print("RESULT: Some verifications FAILED")
    print("=" * 70)

    return all_passed


def main():
    """Run verification on default data directory."""
    import argparse

    parser = argparse.ArgumentParser(description="Verify DataLoader pipeline")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root data directory (default: data)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (default: 32)",
    )

    args = parser.parse_args()

    success = verify_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
