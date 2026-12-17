"""Export the two final models as small weight files for the GitHub release.

- U-Net: the frozen training checkpoint (``last.pt``, epoch 150) without optimizer and
  scheduler state. Kept: ``model``, ``config``, ``epoch``, ``step``, ``val_mse``. Written to
  ``weights/unet_w64_2080/checkpoints/last.pt`` next to the committed ``config.yaml``, so
  ``weights/unet_w64_2080`` works as ``--run`` / ``model.run`` like a training run.
- Diffusion (EDM "Severe"): the ``ema`` weights and ``model_config`` of ``best.pt`` of
  ``edm-w64-mask60-90`` (update 28000), plus its metadata; no raw weights, no optimizer.
  The source file is checked against its SHA-256 first. Written to
  ``weights/edm_w64_mask60_90/best.pt``; the diffusion code reads the ``ema`` key.

Each output is loaded once more and its tensors are compared with the source. A JSON report
(sizes, SHA-256 of the outputs, parameter counts) goes to ``--report``.

Run from the repository root:

    python -m scripts.export_weights \\
        --unet <team repo>/runs/2026-12-16_203044_gaussian_w64_2080/checkpoints/last.pt \\
        --edm <team repo>/runs/edm-w64-mask60-90/best.pt \\
        --report results/weights.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

# SHA-256 of best.pt as recorded by the teammate (results/phase1b/severe/trained.json)
EDM_SHA256 = "bffd327c444d516be14d5e5eb2fa093659bceb6df291cfd7dbcad345c26f0132"
UNET_OUT = Path("weights/unet_w64_2080/checkpoints/last.pt")
EDM_OUT = Path("weights/edm_w64_mask60_90/best.pt")
UNET_KEYS = ("model", "config", "epoch", "step", "val_mse")


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def public_path(path: str | Path) -> str:
    """A path without the machine-specific part: from ``runs``/``dataset``/``results`` on.

    Absolute paths of the training machine would otherwise end up in the released files.
    """
    path = Path(path)
    if not path.is_absolute() and ".." not in path.parts:
        return str(path)
    for index, part in enumerate(path.parts):
        if part in ("runs", "dataset", "results"):
            return str(Path(*path.parts[index:]))
    return path.name


def plain(value: Any) -> Any:
    """Paths to repository-relative strings, recursively (loads with weights_only)."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(plain(item) for item in value)
    if isinstance(value, Path) or (isinstance(value, str) and value.startswith("/")):
        return public_path(value)
    return value


def same_tensors(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    """True if both state dicts have the same keys and identical tensors."""
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def export_unet(source: Path, out: Path) -> dict[str, Any]:
    """Write the U-Net weights without optimizer state; return report entries."""
    from models.unet.prob_unet import ProbUNet

    payload = torch.load(source, map_location="cpu", weights_only=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({key: payload[key] for key in UNET_KEYS}, out)
    loaded = torch.load(out, map_location="cpu", weights_only=True)
    if not same_tensors(loaded["model"], payload["model"]):
        raise RuntimeError("U-Net export differs from the source weights")
    model = ProbUNet.from_config(loaded["config"]["model"])
    model.load_state_dict(loaded["model"])
    return {
        "source": public_path(source),
        "source_bytes": source.stat().st_size,
        "output": str(out),
        "bytes": out.stat().st_size,
        "sha256": sha256(out),
        "epoch": loaded["epoch"],
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def export_edm(source: Path, out: Path) -> dict[str, Any]:
    """Write the EDM ``ema`` weights and config; return report entries."""
    from models.diffusion.model import model_from_config

    digest = sha256(source)
    if digest != EDM_SHA256:
        raise RuntimeError(f"unexpected SHA-256 of {source}: {digest}")
    state = torch.load(source, map_location="cpu", weights_only=False)
    exported = {
        "format_version": state["format_version"],
        "model_config": state["model_config"],
        "ema": state["ema"],
        "update": state["update"],
        "epoch": state["epoch"],
        "best": state["best"],
        "arguments": plain(state["arguments"]),
        "source_sha256": digest,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exported, out)
    loaded = torch.load(out, map_location="cpu", weights_only=True)
    if not same_tensors(loaded["ema"], state["ema"]):
        raise RuntimeError("EDM export differs from the source ema weights")
    model = model_from_config(loaded["model_config"])
    model.load_state_dict(loaded["ema"])
    return {
        "source": public_path(source),
        "source_bytes": source.stat().st_size,
        "source_sha256": digest,
        "output": str(out),
        "bytes": out.stat().st_size,
        "sha256": sha256(out),
        "update": loaded["update"],
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--unet", type=Path, required=True, help="U-Net last.pt")
    parser.add_argument("--edm", type=Path, required=True, help="EDM best.pt")
    parser.add_argument("--report", type=Path, default=Path("results/weights.json"))
    args = parser.parse_args(argv)
    report = {
        "unet": export_unet(args.unet, UNET_OUT),
        "edm": export_edm(args.edm, EDM_OUT),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
