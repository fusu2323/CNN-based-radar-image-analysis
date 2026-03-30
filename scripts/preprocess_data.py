"""
Temporal stratified split for radar image dataset.

Splits data into train/val/test while preserving temporal ordering within each class.
Split ratio: 70% train, 15% validation, 15% test.

Usage:
    python scripts/preprocess_data.py --input-dir data/raw --output-dir data
"""

import argparse
import logging
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CLASSES = ["heavy_rain", "hail", "normal"]


def extract_timestamp(filename: str) -> float:
    """
    Extract timestamp from radar image filename.

    Looks for YYYYMMDD_HHMMSS pattern in filename.
    Falls back to file modification time if pattern not found.

    Args:
        filename: Path or filename to parse

    Returns:
        Timestamp as float (for sorting)
    """
    import re
    import time

    # Look for datetime pattern in filename (e.g., 20240315_143022)
    match = re.search(r"(\d{8})[_-](\d{6})", filename)
    if match:
        date_str, time_str = match.groups()
        try:
            dt = f"{date_str}_{time_str}"
            return time.mktime(time.strptime(dt, "%Y%m%d_%H%M%S"))
        except ValueError:
            pass

    # Fallback: use file modification time
    logger.warning("No timestamp found in filename, using mtime as proxy for temporal ordering")
    return Path(filename).stat().st_mtime


def discover_images(input_dir: Path, classes: List[str]) -> Dict[str, List[Tuple[str, float]]]:
    """
    Discover all radar images in input directory by class.

    Args:
        input_dir: Root directory containing class subdirs
        classes: List of class names

    Returns:
        Dict mapping class_name to [(filepath, timestamp)]
    """
    samples = defaultdict(list)

    for class_name in classes:
        class_dir = input_dir / class_name
        if not class_dir.exists():
            logger.warning(f"Class directory not found: {class_dir}")
            continue

        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            for img_path in class_dir.glob(ext):
                timestamp = extract_timestamp(img_path.name)
                samples[class_name].append((str(img_path), timestamp))

    return samples


def temporal_stratified_split(
    samples: Dict[str, List[Tuple[str, float]]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Split dataset into train/val/test while preserving temporal ordering within each class.

    Each class is split independently at 70/15/15 to maintain class proportions.

    Args:
        samples: Dict mapping class_name to [(filepath, timestamp)]
        val_ratio: Fraction for validation (default 0.15)
        test_ratio: Fraction for test (default 0.15)

    Returns:
        (train_files, val_files, test_files) - lists of filepaths
    """
    train_files = []
    val_files = []
    test_files = []

    train_ratio = 1.0 - val_ratio - test_ratio

    for class_name, class_samples in samples.items():
        # Sort by timestamp (ascending - older first)
        sorted_samples = sorted(class_samples, key=lambda x: x[1])

        n = len(sorted_samples)
        if n == 0:
            logger.warning(f"No samples found for class: {class_name}")
            continue

        # Calculate split indices
        val_cut = int(n * train_ratio)
        test_cut = int(n * (train_ratio + val_ratio))

        # Assign to splits
        train_files.extend([s[0] for s in sorted_samples[:val_cut]])
        val_files.extend([s[0] for s in sorted_samples[val_cut:test_cut]])
        test_files.extend([s[0] for s in sorted_samples[test_cut:]])

        logger.info(
            f"Class '{class_name}': {n} samples -> "
            f"train={val_cut}, val={test_cut - val_cut}, test={n - test_cut}"
        )

    return train_files, val_files, test_files


def copy_to_split(
    files: List[str],
    output_dir: Path,
    split_name: str,
    classes: List[str],
) -> Dict[str, int]:
    """
    Copy files to output directory organized by split and class.

    Args:
        files: List of source filepaths
        output_dir: Root output directory
        split_name: Name of split (train/val/test)
        classes: List of class names

    Returns:
        Dict mapping class_name to count of files copied
    """
    counts = defaultdict(int)

    for filepath in files:
        src = Path(filepath)

        # Determine class from path
        for class_name in classes:
            if f"/{class_name}/" in str(filepath) or f"\\{class_name}\\" in str(filepath):
                dest_dir = output_dir / split_name / class_name
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest_dir / src.name)
                counts[class_name] += 1
                break

    return dict(counts)


def print_distribution(
    train_counts: Dict[str, int],
    val_counts: Dict[str, int],
    test_counts: Dict[str, int],
    classes: List[str],
) -> None:
    """Print class distribution for each split."""
    print("\n" + "=" * 60)
    print("CLASS DISTRIBUTION SUMMARY")
    print("=" * 60)

    header = f"{'Class':<15} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}"
    print(header)
    print("-" * 60)

    train_total = sum(train_counts.values())
    val_total = sum(val_counts.values())
    test_total = sum(test_counts.values())

    for class_name in classes:
        train_n = train_counts.get(class_name, 0)
        val_n = val_counts.get(class_name, 0)
        test_n = test_counts.get(class_name, 0)
        print(f"{class_name:<15} {train_n:>8} {val_n:>8} {test_n:>8} {train_n+val_n+test_n:>8}")

    print("-" * 60)
    print(f"{'TOTAL':<15} {train_total:>8} {val_total:>8} {test_total:>8} {train_total+val_total+test_total:>8}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Temporal stratified split for radar image dataset"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Input directory containing raw data with class subdirs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for train/val/test splits (e.g., data/)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation ratio (default: 0.15)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Test ratio (default: 0.15)",
    )
    parser.add_argument(
        "--classes",
        type=str,
        nargs="+",
        default=CLASSES,
        help=f"Class names (default: {' '.join(CLASSES)})",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        sys.exit(1)

    logger.info(f"Discovering images in {input_dir}...")
    samples = discover_images(input_dir, args.classes)

    total_samples = sum(len(s) for s in samples.values())
    if total_samples == 0:
        logger.error("No images found in input directory")
        sys.exit(1)

    logger.info(f"Found {total_samples} images across {len(samples)} classes")

    # Check if data is already split
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    test_dir = output_dir / "test"

    if train_dir.exists() and val_dir.exists() and test_dir.exists():
        logger.info("Data appears to already be split. Reporting distribution...")

        # Report class distribution for existing split
        train_counts = {}
        val_counts = {}
        test_counts = {}

        for class_name in args.classes:
            train_counts[class_name] = len(list((train_dir / class_name).glob("*"))) if (train_dir / class_name).exists() else 0
            val_counts[class_name] = len(list((val_dir / class_name).glob("*"))) if (val_dir / class_name).exists() else 0
            test_counts[class_name] = len(list((test_dir / class_name).glob("*"))) if (test_dir / class_name).exists() else 0

        print_distribution(train_counts, val_counts, test_counts, args.classes)
        logger.info("Existing split confirmed. No changes made.")
        return

    # Apply temporal stratified split
    logger.info(f"Splitting with train={1-args.val_ratio-args.test_ratio:.0%}, "
                f"val={args.val_ratio:.0%}, test={args.test_ratio:.0%}")

    train_files, val_files, test_files = temporal_stratified_split(
        samples, val_ratio=args.val_ratio, test_ratio=args.test_ratio
    )

    logger.info(f"Copying files to {output_dir}...")

    # Create output directories and copy files
    for split_name, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
        if files:
            counts = copy_to_split(files, output_dir, split_name, args.classes)
            logger.info(f"Split '{split_name}': {len(files)} files")

    # Report final distribution
    train_counts = {}
    val_counts = {}
    test_counts = {}

    for class_name in args.classes:
        train_counts[class_name] = len(list((train_dir / class_name).glob("*"))) if (train_dir / class_name).exists() else 0
        val_counts[class_name] = len(list((val_dir / class_name).glob("*"))) if (val_dir / class_name).exists() else 0
        test_counts[class_name] = len(list((test_dir / class_name).glob("*"))) if (test_dir / class_name).exists() else 0

    print_distribution(train_counts, val_counts, test_counts, args.classes)
    logger.info("Temporal stratified split complete!")


if __name__ == "__main__":
    main()
