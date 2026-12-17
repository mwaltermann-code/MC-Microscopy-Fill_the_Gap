"""Build leakage-safe clean splits and fixed validation/test scar sets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from data.scar import read_image

IMAGE_EXTENSIONS = {".png", ".tif", ".tiff"}
EXPECTED_SHAPE = (200, 300)
SCAN_POOL = "random_rows,pixel_runs,lines,regular_rows"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquisition_group(path: Path) -> str:
    date = re.match(r"(\d{4}-\d{2}-\d{2})", path.name)
    if date:
        return f"date:{date.group(1)}"
    number = re.match(
        r"0*(\d+)\.gwy(?:\s*\(\d+\))?\.(?:tif|tiff)$", path.name, re.IGNORECASE
    )
    if number:
        return f"gwy:{int(number.group(1)):03d}"
    return f"file:{path.stem}"


def inspect_images(source: Path) -> tuple[list[dict[str, object]], list[str]]:
    accepted: list[dict[str, object]] = []
    rejected: list[str] = []
    seen_checksums: dict[str, Path] = {}

    for path in sorted(source.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            image = np.asarray(read_image(path))
        except Exception as exc:  # noqa: BLE001
            rejected.append(f"{path.name}: unreadable ({exc})")
            continue
        if image.ndim != 2 or image.shape != EXPECTED_SHAPE:
            rejected.append(
                f"{path.name}: shape={image.shape}, expected grayscale {EXPECTED_SHAPE}"
            )
            continue
        checksum = sha256(path)
        if checksum in seen_checksums:
            rejected.append(
                f"{path.name}: exact duplicate of {seen_checksums[checksum].name}"
            )
            continue
        seen_checksums[checksum] = path
        accepted.append(
            {
                "path": path,
                "filename": path.name,
                "group": acquisition_group(path),
                "height": image.shape[0],
                "width": image.shape[1],
                "format": path.suffix.lower().lstrip("."),
                "dtype": str(image.dtype),
                "checksum": checksum,
            }
        )
    return accepted, rejected


def assign_groups(
    records: list[dict[str, object]], train_ratio: float, val_ratio: float, seed: int
) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[str(record["group"])].append(record)

    test_ratio = 1.0 - train_ratio - val_ratio
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    targets = {name: len(records) * ratio for name, ratio in ratios.items()}
    result: dict[str, list[dict[str, object]]] = {name: [] for name in ratios}
    counts = {name: 0 for name in ratios}

    rng = random.Random(seed)
    items = list(grouped.items())
    rng.shuffle(items)
    items.sort(key=lambda item: len(item[1]), reverse=True)

    # Reserve one real acquisition-date group for each held-out split. This
    # avoids a nominal split in which validation/test contain only numbered files.
    available = list(items)
    for split in ("val", "test"):
        candidates = [item for item in available if item[0].startswith("date:")]
        if not candidates:
            break
        name, group_records = min(
            candidates,
            key=lambda item: (abs(len(item[1]) - targets[split]), item[0]),
        )
        result[split].extend(group_records)
        counts[split] += len(group_records)
        available.remove((name, group_records))

    # Fill the largest remaining absolute deficit. Whole groups are indivisible,
    # so final counts are intentionally approximate.
    for _, group_records in available:
        split = max(
            ratios, key=lambda name: (targets[name] - counts[name], ratios[name])
        )
        result[split].extend(group_records)
        counts[split] += len(group_records)

    return result


def write_clean_splits(
    assignments: dict[str, list[dict[str, object]]], output: Path
) -> Path:
    clean_root = output / "clean"
    rows: list[dict[str, object]] = []
    for split, records in assignments.items():
        destination_dir = clean_root / split
        destination_dir.mkdir(parents=True, exist_ok=True)
        for record in sorted(records, key=lambda row: str(row["filename"])):
            source = Path(record["path"])
            destination = destination_dir / source.name
            shutil.copy2(source, destination)
            row = {key: value for key, value in record.items() if key != "path"}
            row["source_path"] = str(source.resolve())
            row["split"] = split
            rows.append(row)

    manifest = output / "split_manifest.csv"
    fields = [
        "filename",
        "source_path",
        "split",
        "group",
        "height",
        "width",
        "format",
        "dtype",
        "checksum",
    ]
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def generate_fixed_set(
    clean_dir: Path, output_dir: Path, seed: int, scar_script: Path
) -> None:
    command = [
        sys.executable,
        str(scar_script),
        str(clean_dir.resolve()),
        str(output_dir.resolve()),
        "--mode",
        "random",
        "--pool",
        SCAN_POOL,
        "--variants",
        "3",
        "--min-coverage",
        "0.05",
        "--max-coverage",
        "0.5",
        "--seed",
        str(seed),
    ]
    subprocess.run(command, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("Images"))
    parser.add_argument("--output", type=Path, default=Path("dataset"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--skip-fixed",
        action="store_true",
        help="only create clean splits; do not generate fixed validation/test scars",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_dir():
        raise SystemExit(f"source directory does not exist: {source}")
    if not 0 < args.train_ratio < 1 or not 0 < args.val_ratio < 1:
        raise SystemExit("train and validation ratios must be between 0 and 1")
    if args.train_ratio + args.val_ratio >= 1:
        raise SystemExit("train-ratio + val-ratio must be less than 1")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"output directory is not empty: {output}")

    records, rejected = inspect_images(source)
    print(f"Eligible grayscale 300x200 images: {len(records)}")
    print(f"Rejected images: {len(rejected)}")
    for reason in rejected:
        print(f"  [skip] {reason}")
    if not records:
        raise SystemExit("no eligible images found")

    assignments = assign_groups(records, args.train_ratio, args.val_ratio, args.seed)
    manifest = write_clean_splits(assignments, output)
    for split in ("train", "val", "test"):
        print(f"{split:>5}: {len(assignments[split])} clean images")
    print(f"split manifest: {manifest}")

    if not args.skip_fixed:
        scar_script = Path(__file__).resolve().with_name("scar.py")
        generate_fixed_set(
            output / "clean" / "val", output / "scarred" / "val", 2, scar_script
        )
        generate_fixed_set(
            output / "clean" / "test", output / "scarred" / "test", 3, scar_script
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
