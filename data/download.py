"""Download the SICM image set from Zenodo and build the dataset splits.

Downloads ``Images.zip`` of Zenodo record 24306933 ("SICM images dataset", CC BY-SA 4.0) into
``--downloads``, checks its MD5 (as published by Zenodo) and SHA-256, unpacks it, and runs
``data.create_dataset`` to write ``--output`` (default ``dataset/``): clean train/val/test
splits by acquisition group, ``split_manifest.csv``, and the fixed masked val/test sets with
their ``manifest.csv``. Steps whose output already exists are skipped.

Run from the repository root:

    python -m data.download
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from data import create_dataset

RECORD_URL = "https://zenodo.org/api/records/24306933/files/Images.zip/content"
# Zenodo answers 429 to urllib's default User-Agent.
USER_AGENT = "fill-the-gaps-download/1.0"
ARCHIVE_NAME = "Images.zip"
ARCHIVE_MD5 = "cc497b621a5a376f8034efb9854403f6"
ARCHIVE_SHA256 = "1b1ff55719739388806e37cb6f662b7e8c458384fc2684a75534fddde82251c1"


def file_digest(path: Path, algorithm: str) -> str:
    """Return the hex digest of a file.

    Parameters
    ----------
    path : Path
        File to hash.
    algorithm : str
        ``hashlib`` algorithm name, e.g. ``"md5"`` or ``"sha256"``.

    Returns
    -------
    str
        Hex digest.
    """
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, target: Path) -> None:
    """Download ``url`` to ``target`` via a temporary file (no partial file is left behind)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"downloading {url}")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)


def check_archive(path: Path) -> None:
    """Raise ``ValueError`` if the archive's MD5 or SHA-256 differs from the published value."""
    md5 = file_digest(path, "md5")
    if md5 != ARCHIVE_MD5:
        raise ValueError(f"{path}: MD5 {md5} differs from Zenodo's {ARCHIVE_MD5}")
    sha256 = file_digest(path, "sha256")
    if sha256 != ARCHIVE_SHA256:
        raise ValueError(f"{path}: SHA-256 {sha256} differs from {ARCHIVE_SHA256}")
    print(f"checksums OK: md5 {md5}, sha256 {sha256}")


def unpack(archive: Path, destination: Path) -> None:
    """Unpack ``archive`` into ``destination``, refusing absolute paths and ``..`` members."""
    with zipfile.ZipFile(archive) as handle:
        for name in handle.namelist():
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts or "\\" in name:
                raise ValueError(f"{archive}: unsafe member {name!r}")
        handle.extractall(destination)


def image_folder(root: Path) -> Path:
    """Return the folder that holds the images: ``root`` itself or its single subfolder."""
    entries = [p for p in root.iterdir() if not p.name.startswith(("__MACOSX", "."))]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--downloads", type=Path, default=Path("downloads"))
    parser.add_argument("--output", type=Path, default=Path("dataset"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Download, check, unpack and build the dataset."""
    args = parse_args(argv)
    archive = args.downloads / ARCHIVE_NAME
    if not archive.is_file():
        fetch(RECORD_URL, archive)
    check_archive(archive)
    raw = args.downloads / "Images"
    if not raw.is_dir():
        unpack(archive, raw)
    source = image_folder(raw)
    if args.output.exists() and any(args.output.iterdir()):
        print(f"{args.output} exists and is not empty; dataset not rebuilt")
        return 0
    return create_dataset.main(["--source", str(source), "--output", str(args.output)])


if __name__ == "__main__":
    raise SystemExit(main())
