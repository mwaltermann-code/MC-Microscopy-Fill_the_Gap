"""Write a fixed evaluation set with the target-fraction masks of a config.

For every clean image of ``<data.root>/clean/<source>/`` and every variant, a mask is drawn with
the config's ``data.target_masks`` sampler and the damaged image is written, in the layout of
scar.py's fixed sets, to ``<data.root>/scarred/<name>/``:

- ``<stem>__<methods>__v<variant>.<ext>``: damaged image (missing pixels 0), lossless;
- ``masks/<same name>_mask.png``: mask, 255 = missing;
- ``manifest.csv``: scar.py's columns (``source`` relative to the manifest, e.g.
  ``../../clean/val/x.tiff``; ``label`` = ``target``; ``specs`` as JSON) plus ``target``;
- ``generation.json``: command, config section, seed, git commit.

The set is read by ``ManifestInpaintingDataset`` like the other fixed sets (e.g. via
``data.val_split`` for checkpoint selection). An existing folder is never overwritten. Usage::

    python -m training.make_fixed_set --config configs/gaussian_w64_2080.yaml \
        --source val --name val_2080 --variants 3 --seed 5
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from training.config import load_config, resolve_path
from training.data import build_mask_sampler
from training.run_dir import collect_meta

# isort: split
# data_pipeline, mask_sampler and scar live in src/, which the training package puts on sys.path.
from data_pipeline import EXPECTED_SHAPE, IMAGE_EXTENSIONS, _read_grayscale
from mask_sampler import TargetCoverageSampler
from scar import apply_scar, write_image

LABEL = "target"


def mask_seed(base_seed: int, stem: str, variant: int) -> int:
    """Seed of one mask, from the set's seed, the image stem and the variant.

    Same construction as scar.py's fixed sets, so every image and variant has its own stream.

    Parameters
    ----------
    base_seed : int
        Seed of the set.
    stem : str
        Image file name without extension.
    variant : int
        Variant number.

    Returns
    -------
    int
        Seed in [0, 2**32).
    """
    token = f"{stem}|{LABEL}|{variant}".encode()
    return (base_seed * 1_000_003 + zlib.crc32(token)) % (2**32)


def write_fixed_set(
    sampler: TargetCoverageSampler,
    clean_dir: Path,
    out_dir: Path,
    variants: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    """Draw the masks, write images, masks and manifest.

    Parameters
    ----------
    sampler : TargetCoverageSampler
        Mask sampler.
    clean_dir : Path
        Folder with the clean images.
    out_dir : Path
        New output folder (must not exist).
    variants : int
        Masks per image.
    base_seed : int
        Seed of the set.

    Returns
    -------
    list of dict
        Manifest rows.

    Raises
    ------
    FileExistsError
        If ``out_dir`` exists.
    ValueError
        If ``clean_dir`` holds no images or ``variants`` < 1.
    """
    if variants < 1:
        raise ValueError("variants must be at least 1")
    files = sorted(
        p
        for p in clean_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise ValueError(f"no images in {clean_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in files:
        image = _read_grayscale(path)
        stem = path.name[: -len(path.suffix)]
        source = Path(os.path.relpath(path, out_dir)).as_posix()
        for variant in range(variants):
            seed = mask_seed(base_seed, stem, variant)
            draw = sampler.sample(EXPECTED_SHAPE, seed)
            methods = "+".join(name for name, _ in draw.specs)
            name = f"{stem}__{methods}__v{variant}"
            saved = write_image(
                out_dir / f"{name}{path.suffix.lower()}", apply_scar(image, draw.mask)
            )
            write_image(
                out_dir / "masks" / f"{name}_mask.png", draw.mask.astype(np.uint8) * 255
            )
            rows.append(
                {
                    "source": source,
                    "output": saved.name,
                    "mask": f"masks/{name}_mask.png",
                    "label": LABEL,
                    "variant": variant,
                    "seed": seed,
                    "coverage": round(draw.coverage, 5),
                    "shape": "x".join(map(str, EXPECTED_SHAPE)),
                    "dtype": str(image.dtype),
                    "fill": "black",
                    "kept_rows": "",
                    "specs": json.dumps(draw.specs),
                    "target": round(draw.target, 5),
                }
            )
    with (out_dir / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: list[str] | None = None) -> None:
    """Write the set and print a short summary.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (default: ``sys.argv``).

    Raises
    ------
    ValueError
        If the config has no ``data.target_masks`` section.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--source", required=True, help="clean split, e.g. val")
    parser.add_argument(
        "--name", required=True, help="name of the new set, e.g. val_2080"
    )
    parser.add_argument("--variants", type=int, required=True, help="masks per image")
    parser.add_argument("--seed", type=int, required=True, help="seed of the set")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.set)
    sampler = build_mask_sampler(config)
    if sampler is None:
        raise ValueError("the config has no data.target_masks section")
    root = resolve_path(config["data"]["root"])
    out_dir = root / "scarred" / args.name
    rows = write_fixed_set(
        sampler, root / "clean" / args.source, out_dir, args.variants, args.seed
    )
    record = collect_meta(
        args.seed,
        {
            "source": args.source,
            "variants": args.variants,
            "target_masks": config["data"]["target_masks"],
        },
    )
    (out_dir / "generation.json").write_text(json.dumps(record, indent=2) + "\n")
    coverage = np.array([float(r["coverage"]) for r in rows])
    print(
        f"{len(rows)} images -> {out_dir}; coverage min {coverage.min():.3f} "
        f"median {np.median(coverage):.3f} max {coverage.max():.3f}"
    )


if __name__ == "__main__":
    main()
