"""Throughput check of the training data loader (code plan, section 12 step 1).

Measures, with the loader settings of a config:

1. cost per sample in a single process: reading one clean image, and a full training sample
   (read + random mask + damage + tensors), so the share of file reading is visible;
2. samples per second of the full training loader (workers, pinned memory, copy to the GPU)
   over one or more epochs; the first epoch may include cold NFS reads, later ones should hit
   the OS file cache.

Prints a summary to the terminal and writes no files. Usage::

    python -m training.check_loader --config configs/dry_run.yaml [--epochs 2] [--set k=v]
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any

import torch

from training.config import load_config
from training.data import build_dataset, build_loader

# isort: split
# data_pipeline lives in src/, which the training package puts on sys.path.
from data_pipeline import _read_grayscale


def time_single_process(dataset: Any, n_samples: int) -> dict[str, float]:
    """Time image reading and full sample creation in the current process.

    Parameters
    ----------
    dataset : DynamicInpaintingDataset
        Training dataset.
    n_samples : int
        Number of samples to time (spread over the dataset).

    Returns
    -------
    dict
        Median milliseconds per image read (``read_ms``) and per full sample (``sample_ms``).
    """
    step = max(1, len(dataset) // n_samples)
    indices = list(range(0, len(dataset), step))[:n_samples]
    read_times, sample_times = [], []
    for index in indices:
        path = dataset.files[index // dataset.variants_per_image]
        start = time.perf_counter()
        _read_grayscale(path)
        read_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        dataset[index]
        sample_times.append(time.perf_counter() - start)
    return {
        "read_ms": 1e3 * statistics.median(read_times),
        "sample_ms": 1e3 * statistics.median(sample_times),
    }


def time_loader_epoch(
    loader: torch.utils.data.DataLoader, device: torch.device, max_batches: int | None
) -> dict[str, float]:
    """Iterate the loader once, copying each batch to ``device``, and time it.

    Parameters
    ----------
    loader : DataLoader
        Training loader.
    device : torch.device
        Target device of the copies (``non_blocking``).
    max_batches : int, optional
        Stop after this many batches.

    Returns
    -------
    dict
        ``seconds``, ``samples``, ``samples_per_s``, ``first_batch_s`` (start-up latency) and
        ``max_wait_s`` (longest wait for a later batch).
    """
    start = time.perf_counter()
    last = start
    first_batch_s, max_wait_s, samples = 0.0, 0.0, 0
    for i, batch in enumerate(loader):
        for key in ("input", "target", "missing_mask"):
            batch[key].to(device, non_blocking=True)
        now = time.perf_counter()
        if i == 0:
            first_batch_s = now - start
        else:
            max_wait_s = max(max_wait_s, now - last)
        last = now
        samples += batch["input"].shape[0]
        if max_batches is not None and i + 1 >= max_batches:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    return {
        "seconds": seconds,
        "samples": samples,
        "samples_per_s": samples / seconds,
        "first_batch_s": first_batch_s,
        "max_wait_s": max_wait_s,
    }


def main(argv: list[str] | None = None) -> None:
    """Run the throughput check and print the results.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (default: ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--epochs", type=int, default=2, help="loader epochs to time")
    parser.add_argument(
        "--max-batches", type=int, default=None, help="batches per epoch"
    )
    parser.add_argument(
        "--single-samples", type=int, default=50, help="samples timed in-process"
    )
    args = parser.parse_args(argv)

    config = load_config(args.config, args.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = config["data"]
    print(
        f"device={device} batch_size={data['batch_size']} num_workers={data['num_workers']} "
        f"prefetch_factor={data['prefetch_factor']} "
        f"masks={'target_masks' if 'target_masks' in data else data['damage_pool']}"
    )

    start = time.perf_counter()
    train_set = build_dataset(config, "train")
    print(
        f"train set: {len(train_set)} samples, built in {time.perf_counter() - start:.1f} s"
    )

    single = time_single_process(train_set, args.single_samples)
    print(
        f"single process (median of {args.single_samples}): read {single['read_ms']:.1f} ms, "
        f"full sample {single['sample_ms']:.1f} ms "
        f"(-> about {1e3 / single['sample_ms']:.0f} samples/s per worker)"
    )

    loader = build_loader(config, train_set, shuffle=True, seed=int(config["seed"]))
    for epoch in range(args.epochs):
        train_set.set_epoch(epoch)
        result = time_loader_epoch(loader, device, args.max_batches)
        print(
            f"epoch {epoch}: {result['samples']} samples in {result['seconds']:.1f} s "
            f"= {result['samples_per_s']:.0f} samples/s "
            f"({result['samples_per_s'] / int(data['batch_size']):.1f} batches/s); "
            f"first batch {result['first_batch_s']:.2f} s, longest later wait "
            f"{result['max_wait_s']:.2f} s"
        )


if __name__ == "__main__":
    main()
