"""Batched EDM inference for adaptive row scanning."""

import torch

from models.diffusion.infer import precision_context
from models.diffusion.model import model_from_config


class EDMPredictor:
    def __init__(
        self,
        device,
        checkpoint,
        samples=32,
        steps=24,
        sigma_max=5.0,
        rho=7.0,
        seed=20000,
        precision="bf16",
    ):
        if samples < 2:
            raise ValueError(
                "At least two draws are required for sample standard deviation"
            )
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = model_from_config(state["model_config"])
        self.model.load_state_dict(state["ema"])
        self.model.to(self.device).eval()
        self.precision = precision
        self.options = {"steps": steps, "sigma_max": sigma_max, "rho": rho}
        self.samples = samples
        self.seed = seed

    @torch.inference_mode()
    def predict(self, x):
        observed = x[:, 1:2].bool()
        damaged = x[:, :1].masked_fill(~observed, 0)
        seeds = range(self.seed, self.seed + self.samples)
        with precision_context(self.device, self.precision):
            draws = self.model.sample(
                damaged, (~observed).float(), seeds=seeds, **self.options
            )
        self.seed += self.samples
        std, mean = torch.std_mean(draws.float(), dim=0, unbiased=True)
        mean = torch.where(observed, damaged, mean)
        std = std.masked_fill(observed, 0)
        if not (mean.isfinite().all() and std.isfinite().all()):
            raise ValueError("Non-finite EDM predictions")
        return mean[:, 0], std[:, 0]
