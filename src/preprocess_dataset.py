#!/usr/bin/env python3
"""Preprocess the facial age dataset with balancing, augmentation, and stratified splits.

Steps:
- Scan the raw dataset arranged as age-specific folders (e.g., 001, 002, ...).
- Undersample majority classes and augment minority classes to reach target counts.
- Create stratified train/val/test splits so every age with enough samples appears in each split.
- Save split metadata and class weights for model training.

Default targets follow the EDA recommendations:
- Cap dominant classes at 300 samples (e.g., age 1 is reduced from 1,112 to ~300).
- Boost sparse classes up to 50 samples via light, age-preserving augmentations.

Example:
    python src/preprocess_dataset.py \\
        --data-root data/raw/face_age_data_set \\
        --output-root data/processed/balanced_splits \\
        --min-target 50 --max-per-class 300 --train-ratio 0.7 --val-ratio 0.15
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from PIL import Image, ImageEnhance, ImageOps


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class Sample:
    age: int
    path: Path
    is_augmented: bool
    aug_index: int | None = None


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Balance, augment, and split the facial age dataset.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=repo_root / "data" / "raw" / "face_age_data_set",
        help="Root directory containing age folders (e.g., 001, 002, ...).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "data" / "processed" / "balanced_splits",
        help="Destination for balanced train/val/test splits.",
    )
    parser.add_argument("--min-target", type=int, default=50, help="Minimum samples per age after augmentation.")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=300,
        help="Maximum samples per age after undersampling (controls dominant ages like age 1).",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Portion of data assigned to the train split.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Portion of data assigned to the val split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic splits.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing output directory before writing new splits.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.train_ratio <= 0 or args.val_ratio < 0:
        raise ValueError("train_ratio must be > 0 and val_ratio must be >= 0.")
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be < 1 to leave room for the test split.")
    if args.min_target <= 0 or args.max_per_class <= 0:
        raise ValueError("min_target and max_per_class must be positive.")
    if args.max_per_class < args.min_target:
        raise ValueError("max_per_class must be >= min_target.")
    if not args.data_root.exists():
        raise FileNotFoundError(f"Data root not found: {args.data_root}")


def find_age_index(data_root: Path) -> Dict[int, List[Path]]:
    age_index: Dict[int, List[Path]] = {}
    for age_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        try:
            age = int(age_dir.name)
        except ValueError:
            continue
        images = [
            p
            for p in age_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if images:
            age_index[age] = sorted(images)
    if not age_index:
        raise RuntimeError(f"No age-labeled folders with supported images found in {data_root}")
    return age_index


def build_balanced_samples(
    age_index: Dict[int, List[Path]],
    min_target: int,
    max_per_class: int,
    rng: random.Random,
) -> List[Sample]:
    samples: List[Sample] = []
    for age, files in age_index.items():
        if len(files) > max_per_class:
            files = rng.sample(files, max_per_class)
        target_count = max(min_target, len(files))
        aug_needed = max(0, target_count - len(files))
        samples.extend(Sample(age=age, path=p, is_augmented=False) for p in files)
        for aug_idx in range(aug_needed):
            source = rng.choice(files)
            samples.append(Sample(age=age, path=source, is_augmented=True, aug_index=aug_idx))
    return samples


def split_counts(total: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    if total == 1:
        return 1, 0, 0
    if total == 2:
        return 1, 0, 1
    train = max(1, int(round(total * train_ratio)))
    val = max(1, int(round(total * val_ratio)))
    test = max(1, total - train - val)
    while train + val + test > total:
        if train >= val and train >= test and train > 1:
            train -= 1
        elif val >= train and val >= test and val > 1:
            val -= 1
        elif test > 1:
            test -= 1
        else:
            break
    return train, val, test


def stratified_split(
    samples: Sequence[Sample],
    train_ratio: float,
    val_ratio: float,
    rng: random.Random,
) -> Dict[str, List[Sample]]:
    split_map: Dict[str, List[Sample]] = {"train": [], "val": [], "test": []}
    by_age: Dict[int, List[Sample]] = defaultdict(list)
    for sample in samples:
        by_age[sample.age].append(sample)
    for age, group in by_age.items():
        rng.shuffle(group)
        train_n, val_n, test_n = split_counts(len(group), train_ratio, val_ratio)
        split_map["train"].extend(group[:train_n])
        split_map["val"].extend(group[train_n : train_n + val_n])
        split_map["test"].extend(group[train_n + val_n : train_n + val_n + test_n])
    return split_map


def ensure_unique_destination(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    counter = 1
    while True:
        candidate = dest.with_name(f"{stem}_dup{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def augment_image(image_path: Path, rng: random.Random) -> Image.Image:
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        angle = rng.uniform(-15, 15)
        brightness = rng.uniform(0.85, 1.15)
        contrast = rng.uniform(0.85, 1.15)
        do_flip = rng.random() < 0.5
        augmented = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
        augmented = ImageEnhance.Brightness(augmented).enhance(brightness)
        augmented = ImageEnhance.Contrast(augmented).enhance(contrast)
        if do_flip:
            augmented = ImageOps.mirror(augmented)
        return augmented


def write_splits(
    split_map: Dict[str, List[Sample]],
    output_root: Path,
    rng: random.Random,
) -> Dict[str, Counter]:
    counts: Dict[str, Counter] = {split: Counter() for split in split_map}
    metadata_path = output_root / "metadata.csv"
    metadata_rows: List[Dict[str, str]] = []
    for split, items in split_map.items():
        for sample in items:
            age_dir = output_root / split / f"{sample.age:03d}"
            age_dir.mkdir(parents=True, exist_ok=True)
            if sample.is_augmented:
                aug_id = sample.aug_index if sample.aug_index is not None else counts[split][sample.age]
                dest_name = f"{sample.path.stem}_aug{aug_id:03d}{sample.path.suffix}"
                dest_path = age_dir / dest_name
                dest_path = ensure_unique_destination(dest_path)
                augmented = augment_image(sample.path, rng)
                augmented.save(dest_path)
            else:
                dest_path = ensure_unique_destination(age_dir / sample.path.name)
                shutil.copy2(sample.path, dest_path)
            counts[split][sample.age] += 1
            metadata_rows.append(
                {
                    "split": split,
                    "age": str(sample.age),
                    "relative_path": str(dest_path.relative_to(output_root)),
                    "is_augmented": str(sample.is_augmented),
                    "source_image": str(sample.path),
                }
            )
    with metadata_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "age", "relative_path", "is_augmented", "source_image"])
        writer.writeheader()
        writer.writerows(metadata_rows)
    return counts


def compute_class_weights(counter: Counter) -> Dict[str, float]:
    if not counter:
        return {}
    total = sum(counter.values())
    classes = len(counter)
    return {str(age): total / (classes * count) for age, count in counter.items() if count > 0}


def main() -> None:
    args = parse_args()
    validate_args(args)
    rng = random.Random(args.seed)

    if args.output_root.exists() and args.overwrite:
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    age_index = find_age_index(args.data_root)
    balanced_samples = build_balanced_samples(age_index, args.min_target, args.max_per_class, rng)
    splits = stratified_split(balanced_samples, args.train_ratio, args.val_ratio, rng)
    split_counts = write_splits(splits, args.output_root, rng)

    weights = compute_class_weights(split_counts["train"])
    summary = {
        "config": {
            "data_root": str(args.data_root),
            "output_root": str(args.output_root),
            "min_target": args.min_target,
            "max_per_class": args.max_per_class,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": 1 - args.train_ratio - args.val_ratio,
            "seed": args.seed,
        },
        "per_split_counts": {split: dict(counts) for split, counts in split_counts.items()},
        "class_weights_for_train": weights,
    }
    with (args.output_root / "class_weights.json").open("w") as f:
        json.dump(weights, f, indent=2)
    with (args.output_root / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote balanced splits to {args.output_root}")
    print(f"Train/val/test counts per age: {summary['per_split_counts']}")
    print("Class weights saved to class_weights.json")


if __name__ == "__main__":
    main()
