"""Generate or verify portable Phase 1 inputs. See PHASE1_BENCHMARK.md."""

import argparse, csv, json, shutil, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    with Image.open(p) as im:
        a = np.array(im)
    if (
        a.shape != (200, 300)
        or a.dtype.kind not in "ui"
        or a.max() > 65535
        or a.min() < 0
    ):
        raise ValueError(p)
    return a.astype("uint16")


def order(pattern, seed):
    """Rank missing elements once per image for nested random masks."""
    rng = np.random.Generator(np.random.PCG64(seed))
    if pattern == "random_rows":
        return rng.permutation(200)
    if pattern == "regular_rows":
        return None
    blocks = []
    for start in range(0, 60000, 300):
        i = start
        while i < start + 300:
            j = min(start + 300, i + int(rng.integers(5, 21)))
            blocks.append(np.arange(i, j))
            i = j
    rng.shuffle(blocks)
    return np.concatenate(blocks)


def mask(rank, n):
    m = np.zeros((200, 300), bool)
    if rank is None:
        m[np.floor((np.arange(n // 300) + 0.5) * 60000 / n).astype(int)] = True
    elif len(rank) == 200:
        m[rank[: n // 300]] = True
    else:
        m.flat[rank[:n]] = True
    return m


def hashes(root):
    return "".join(
        f"{digest(p.read_bytes())}  {p.relative_to(root).as_posix()}\n"
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "checksums.sha256"
    )


def table(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def generate(a):
    root = a.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "benchmark_config.json").write_text(
        json.dumps(dict(version="2.0", **vars(a)), default=str, indent=2)
    )
    stats = []
    for split, base in [("validation", a.validation_seed), ("test", a.test_seed)]:
        clean = root / "clean" / split
        d = root / "scarred" / split
        for folder in (clean, d / "masks", d / "damaged"):
            folder.mkdir(parents=True)
        rows = []
        preview = []
        for p in sorted((a.source / split).iterdir()):
            if p.suffix.lower() not in (".png", ".tif", ".tiff"):
                continue
            x = read(p)
            shutil.copyfile(p, clean / p.name)
            for label in a.patterns:
                for v in range(a.variants):
                    seed = int(
                        digest(f"{base}|{split}|{p.name}|{label}|{v}".encode())[:8], 16
                    )
                    rank = order(label, seed)
                    for f in a.fractions:
                        n = round(f * 60000)
                        if not 0 < n < 60000 or n % 300:
                            raise ValueError(f)
                        m = mask(rank, n)
                        if rank is None:
                            m = np.roll(m, v, axis=0)
                        stem = f"{p.name}__{label}__p{round(f * 100):03}__v{v:02}"
                        out = f"damaged/{stem}.tiff"
                        mp = f"masks/{stem}.png"
                        y = x.copy()
                        y[m] = 0
                        tifffile.imwrite(d / out, y, metadata=None)
                        Image.fromarray(m.astype("uint8") * 255).save(d / mp)
                        if len(list(clean.iterdir())) == 1:
                            preview.append(y)
                        rows.append(
                            dict(
                                sample_id=stem,
                                source=p.name,
                                output=out,
                                mask=mp,
                                split=split,
                                label=label,
                                variant=v,
                                seed=seed,
                                coverage=m.mean(),
                                target_coverage=f,
                                missing_pixels=n,
                                shape="200x300",
                                dtype="uint16",
                                fill="black",
                                specs=json.dumps([[label, dict(fraction=f)]]),
                            )
                        )
        table(d / "manifest.csv", rows)
        if a.generate_previews:
            (root / "previews").mkdir(exist_ok=True)
            Image.fromarray(
                (
                    np.block(
                        [
                            preview[i : i + len(a.fractions)]
                            for i in range(0, len(preview), len(a.fractions))
                        ]
                    )
                    >> 8
                ).astype("uint8")
            ).save(root / "previews" / f"{split}.jpg")
        for label in a.patterns:
            for f in a.fractions:
                stats.append(
                    dict(
                        split=split,
                        pattern=label,
                        fraction=f,
                        count=sum(
                            r["label"] == label and r["coverage"] == f for r in rows
                        ),
                    )
                )
    table(root / "dataset_statistics.csv", stats)
    guide = Path(__file__).with_name("phase1_readme.md")
    if guide.exists():
        shutil.copyfile(guide, root / "README.md")
    (root / "checksums.sha256").write_text(hashes(root))


def verify(root):
    if hashes(root) != (root / "checksums.sha256").read_text():
        raise ValueError("checksum mismatch")
    config = json.loads((root / "benchmark_config.json").read_text())
    seen = set()
    for split in ("validation", "test"):
        d = root / "scarred" / split
        rows = list(csv.DictReader((d / "manifest.csv").open()))
        sources = {r["source"] for r in rows}
        expected = {
            (s, l, f, v)
            for s in sources
            for l in config["patterns"]
            for f in config["fractions"]
            for v in range(config["variants"])
        }
        if (
            len(sources) != 52
            or len(rows) != len(expected)
            or len({r["sample_id"] for r in rows}) != len(rows)
        ):
            raise ValueError(split)
        targets = {s: read(root / "clean" / split / s) for s in sources}
        keys = {digest(x.tobytes()) for x in targets.values()}
        if keys & seen:
            raise ValueError("split leakage")
        seen.update(keys)
        for r in rows:
            f = float(r["coverage"])
            expected.remove((r["source"], r["label"], f, int(r["variant"])))
            x = targets[r["source"]]
            m = read(d / r["mask"])
            if (
                not np.isin(m, [0, 255]).all()
                or np.count_nonzero(m) != round(f * x.size)
                or not np.array_equal(read(d / r["output"]), np.where(m, 0, x))
            ):
                raise ValueError(r)
        print(split, len(rows), "verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("dataset/clean"))
    p.add_argument("--output", type=Path, default=Path("dataset/phase1_v2"))
    p.add_argument(
        "--patterns",
        nargs="+",
        default=["regular_rows", "random_rows", "pixel_runs"],
        choices=["regular_rows", "random_rows", "pixel_runs"],
    )
    p.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    )
    for k, v in [("validation-seed", 2), ("test-seed", 3), ("variants", 1)]:
        p.add_argument("--" + k, type=int, default=v)
    for k in ("verify-only", "generate-previews", "package"):
        p.add_argument("--" + k, action="store_true")
    a = p.parse_args()
    if not a.verify_only:
        generate(a)
    verify(a.output)
    if a.package:
        shutil.make_archive(str(a.output), "zip", a.output.parent, a.output.name)
