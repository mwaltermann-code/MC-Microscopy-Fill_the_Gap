"""Model inference for row masks: (frame, scanned rows) -> (mean, calibrated std).

Any model can be used through the *predictor* interface: an object with a method
``predict(x) -> (mean, std)``. ``x`` is a float tensor ``[B, 2, H, W]`` on the predictor's
device (channel 0 the frame with unscanned rows set to 0, channel 1 the observed mask,
1 = scanned; normalised units raw / 65535). ``mean`` and ``std`` are ``[B, H, W]`` tensors in the
same units; ``std`` is None for a model without uncertainty.

Model section of a scanning config (keys)::

    run: runs/<training run>        # our U-Net (UNetPredictor), or ...
    checkpoint: last
    n_samples: 1                    # prior samples (prob mode only)
    seed: 0
    predictor: <module>:<factory>   # ... any other model: factory(**kwargs, device=...)
    kwargs: {}

Calibration section: ``from: runs/<evaluation run>`` (reads ``calibration.json``), ``from:
<file>.json`` (a JSON file with a ``scale`` key) or ``scale: <number>``; the std is
multiplied by that scale.

A model with a per-image function in the convention of the team benchmark
(``predict(image, missing)``, ``missing`` True = not measured) is wrapped by
``FunctionPredictor``; the factory then only returns ``FunctionPredictor(function)``.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from evaluation.predict import load_model, predict_mean_std
from training.config import resolve_path
from training.train import autocast, set_backends


class Predictor(Protocol):
    """Interface of a model used by the scanning scripts (see the module docstring)."""

    device: torch.device

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Mean and std ``[B, H, W]`` for inputs ``[B, 2, H, W]``."""
        ...


class UNetPredictor:
    """The probabilistic U-Net of ``models.unet.prob_unet`` as a predictor.

    Parameters
    ----------
    run : Path
        Training run directory.
    checkpoint : str
        Checkpoint name in ``<run>/checkpoints/`` (e.g. ``last``).
    device : torch.device
        Device.
    n_samples : int
        Prior samples K (``prob`` mode; ignored otherwise).
    seed : int
        Seed of the latent samples; the generator is reset for every call, so a frame gives
        the same output whatever else is in the batch history.
    """

    def __init__(
        self,
        run: Path,
        checkpoint: str,
        device: torch.device,
        n_samples: int = 1,
        seed: int = 0,
    ) -> None:
        self.device = device
        self.model, self.epoch = load_model(run, checkpoint, device)
        self.model.eval()
        optim = self._run_config(run, checkpoint)["optim"]
        set_backends(optim)
        self.bf16 = bool(optim["bf16"])
        self.n_samples = int(n_samples)
        self.seed = int(seed)

    @staticmethod
    def _run_config(run: Path, checkpoint: str) -> dict[str, Any]:
        """Training config stored in the checkpoint."""
        path = run / "checkpoints" / f"{checkpoint}.pt"
        return torch.load(path, map_location="cpu", weights_only=True)["config"]

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Mean and unscaled total std ``[B, H, W]`` (float32)."""
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        with autocast(self.device, self.bf16):
            mean, std = predict_mean_std(self.model, x, self.n_samples, generator)
        return mean.float(), (None if std is None else std.float())


ImageFunction = Callable[
    [np.ndarray, np.ndarray], "np.ndarray | tuple[np.ndarray, np.ndarray | None]"
]
"""``function(image, missing) -> mean`` or ``(mean, std)``, see ``FunctionPredictor``."""


class FunctionPredictor:
    """Predictor from a function that fills in one image (team benchmark convention).

    ``function(image, missing)`` gets one frame ``image`` ``[H, W]`` float32 in normalised
    units (raw / 65535) with the unscanned rows set to 0, and ``missing`` ``[H, W]`` bool
    (True = not measured). It returns the mean ``[H, W]`` in the same units, or
    ``(mean, std)`` with the uncalibrated std in the same units (not x 65535). The images of a
    batch are passed one at a time; for faster runs write a predictor with a batched
    ``predict`` instead.

    Parameters
    ----------
    function : ImageFunction
        The model's fill-in function; it moves data to its own device.
    """

    def __init__(self, function: ImageFunction) -> None:
        self.function = function
        self.device = torch.device("cpu")

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Mean and std ``[B, H, W]`` (std None if the function returns no std).

        Raises
        ------
        ValueError
            If an output has the wrong shape or is not finite, or the std is returned for
            some images only.
        """
        images = x[:, 0].cpu().numpy()
        missing = x[:, 1].cpu().numpy() < 0.5
        means, stds = [], []
        for image, miss in zip(images, missing):
            out = self.function(image, miss)
            mean, std = out if isinstance(out, tuple) else (out, None)
            for name, value in (("mean", mean), ("std", std)):
                if value is None:
                    continue
                value = np.asarray(value)
                if value.shape != image.shape or not np.all(np.isfinite(value)):
                    raise ValueError(f"{name} must be finite with shape {image.shape}")
            means.append(np.asarray(mean, dtype=np.float32))
            if std is not None:
                stds.append(np.asarray(std, dtype=np.float32))
        if stds and len(stds) != len(means):
            raise ValueError("function returned a std for some images only")
        mean_out = torch.from_numpy(np.stack(means))
        return mean_out, (torch.from_numpy(np.stack(stds)) if stds else None)


def load_predictor(section: dict[str, Any], device: torch.device) -> Predictor:
    """Predictor from the model section of a config (see the module docstring).

    Raises
    ------
    ValueError
        If neither ``run`` nor ``predictor`` is given, or both are.
    """
    has_run, has_factory = "run" in section, "predictor" in section
    if has_run == has_factory:
        raise ValueError("model section needs exactly one of 'run' and 'predictor'")
    if has_run:
        return UNetPredictor(
            resolve_path(section["run"]),
            str(section.get("checkpoint", "last")),
            device,
            n_samples=int(section.get("n_samples", 1)),
            seed=int(section.get("seed", 0)),
        )
    module_name, _, factory_name = str(section["predictor"]).partition(":")
    if not factory_name:
        raise ValueError("predictor must be given as '<module>:<factory>'")
    factory = getattr(importlib.import_module(module_name), factory_name)
    return factory(**dict(section.get("kwargs") or {}), device=device)


def load_scale(section: dict[str, Any]) -> float:
    """Calibration scale from ``from`` (evaluation run or JSON file) or ``scale``.

    Raises
    ------
    ValueError
        If both or neither key is given, or the scale is not positive.
    FileNotFoundError
        If ``calibration.json`` is missing.
    """
    if ("from" in section) == ("scale" in section):
        raise ValueError("calibration section needs exactly one of 'from' and 'scale'")
    if "scale" in section:
        scale = float(section["scale"])
    else:
        path = resolve_path(section["from"])
        if not path.is_file():  # an evaluation run directory
            path = path / "calibration.json"
        if not path.is_file():
            raise FileNotFoundError(f"calibration file not found: {path}")
        scale = float(json.loads(path.read_text())["scale"])
    if scale <= 0:
        raise ValueError(f"calibration scale must be positive, got {scale}")
    return scale


def build_input(frames: np.ndarray, scanned: np.ndarray) -> torch.Tensor:
    """Model input for frames with only the scanned rows measured.

    Parameters
    ----------
    frames : np.ndarray
        ``[B, H, W]`` clean frames, normalised.
    scanned : np.ndarray
        ``[B, H]`` bool, True = row measured.

    Returns
    -------
    torch.Tensor
        ``[B, 2, H, W]`` float32: frame with unscanned rows 0 (``fill="black"`` of the data
        pipeline), observed mask.
    """
    if frames.ndim != 3 or scanned.shape != frames.shape[:2]:
        raise ValueError(
            f"frames [B, H, W] and scanned [B, H] expected, got {frames.shape}, "
            f"{scanned.shape}"
        )
    observed = np.broadcast_to(scanned[:, :, None], frames.shape).astype(np.float32)
    x = np.stack([frames.astype(np.float32) * observed, observed], axis=1)
    return torch.from_numpy(x)


class RowInference:
    """Predict frames from scanned rows in batches; std calibrated.

    Parameters
    ----------
    predictor : Predictor
        Model.
    scale : float
        Calibration scale for the std.
    batch_size : int
        Inputs per forward pass.
    """

    def __init__(self, predictor: Predictor, scale: float, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.predictor = predictor
        self.scale = float(scale)
        self.batch_size = int(batch_size)

    @torch.no_grad()
    def __call__(
        self, frames: np.ndarray, scanned: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Mean and calibrated std ``[B, H, W]`` (float32 numpy; std None without std).

        Parameters
        ----------
        frames : np.ndarray
            ``[B, H, W]`` clean frames, normalised.
        scanned : np.ndarray
            ``[B, H]`` bool, True = row measured.
        """
        x = build_input(frames, scanned)
        means, stds = [], []
        for start in range(0, x.shape[0], self.batch_size):
            chunk = x[start : start + self.batch_size].to(self.predictor.device)
            mean, std = self.predictor.predict(chunk)
            means.append(mean.float().cpu().numpy())
            if std is not None:
                stds.append(self.scale * std.float().cpu().numpy())
        if stds and len(stds) != len(means):
            raise ValueError("predictor returned a std for some batches only")
        return np.concatenate(means), (np.concatenate(stds) if stds else None)
