"""Rebuild the data of benchmark v2 (``benchmark/dataset/``) from ``dataset/``.

The benchmark bundle in ``benchmark/`` holds code and docs only; its ``SHA256SUMS`` also lists
every data file. This script recreates them and checks the result against ``SHA256SUMS``:

1. Benchmark A (mixed masks, 5-50 % missing): copies the clean val/test images and the fixed
   masked sets of ``dataset/`` (built by ``python -m data.download``) to
   ``benchmark/dataset/{clean,scarred}/{validation,test}``, with the manifest's ``source``
   column reduced to the file name (portable bundle).
2. Benchmark B (controlled masks, 10-90 % in 10 % steps): runs the bundle's generator
   ``python -m src.generate_phase1_dataset --generate-previews --package`` inside
   ``benchmark/`` (``--package`` also writes ``dataset/phase1_v2.zip`` and is recorded in
   ``benchmark_config.json``, as in the original build).
3. Runs ``sha256sum -c SHA256SUMS`` equivalent in Python.

Run from the repository root:

    python -m scripts.build_benchmark
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS = {"val": "validation", "test": "test"}


def copy_mixed_set(dataset: Path, bundle_data: Path) -> None:
    """Copy clean and masked val/test sets into the bundle layout (benchmark A).

    Parameters
    ----------
    dataset : Path
        Output of ``data.download`` (``clean/<split>``, ``scarred/<split>``).
    bundle_data : Path
        ``benchmark/dataset``; must not hold the A sets yet.
    """
    for src_split, dst_split in SPLITS.items():
        shutil.copytree(
            dataset / "clean" / src_split, bundle_data / "clean" / dst_split
        )
        target = bundle_data / "scarred" / dst_split
        shutil.copytree(
            dataset / "scarred" / src_split,
            target,
            ignore=shutil.ignore_patterns("manifest.csv"),
        )
        with (dataset / "scarred" / src_split / "manifest.csv").open(
            newline=""
        ) as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            row["source"] = Path(row["source"]).name
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)
        (target / "manifest.csv").write_bytes(buffer.getvalue().encode("utf-8"))


def check_sums(bundle: Path) -> list[str]:
    """Return the files of ``bundle/SHA256SUMS`` that are missing or differ."""
    bad = []
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = bundle / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            bad.append(name)
    return bad


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--bundle", type=Path, default=REPO_ROOT / "benchmark")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build benchmark A and B data and verify all bundle checksums."""
    args = parse_args(argv)
    bundle_data = args.bundle / "dataset"
    if bundle_data.exists():
        raise SystemExit(f"{bundle_data} exists; remove it to rebuild")
    copy_mixed_set(args.dataset, bundle_data)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.generate_phase1_dataset",
            "--generate-previews",
            "--package",
        ],
        cwd=args.bundle,
        check=True,
    )
    bad = check_sums(args.bundle)
    total = len((args.bundle / "SHA256SUMS").read_text().splitlines())
    if bad:
        print(f"{len(bad)} of {total} files differ from SHA256SUMS, e.g. {bad[:5]}")
        return 1
    print(f"all {total} files match SHA256SUMS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
