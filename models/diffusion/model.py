"""Mask-conditioned EDM for probabilistic microscopy inpainting.

Loader-facing image tensors use the ``[0, 1]`` convention from
``data_pipeline.py``.  The diffusion state uses ``[-1, 1]`` internally.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _group_count(channels: int, maximum: int = 16) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _expand_sigma(
    sigma: torch.Tensor | float, batch: int, device: torch.device
) -> torch.Tensor:
    sigma = torch.as_tensor(sigma, device=device, dtype=torch.float32)
    if sigma.ndim == 0:
        sigma = sigma.repeat(batch)
    if sigma.shape != (batch,):
        raise ValueError(
            f"sigma must be scalar or shape ({batch},), got {tuple(sigma.shape)}"
        )
    return sigma


class FourierNoiseEmbedding(nn.Module):
    """Deterministic Fourier features followed by a small MLP."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        if embedding_dim % 2:
            raise ValueError("embedding_dim must be even")
        half = embedding_dim // 2
        frequencies = torch.exp(
            -math.log(10_000.0) * torch.arange(half) / max(half - 1, 1)
        )
        self.register_buffer("frequencies", frequencies)
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(embedding_dim * 4, embedding_dim * 4),
        )

    @property
    def output_dim(self) -> int:
        return self.projection[-1].out_features

    def forward(self, noise_level: torch.Tensor) -> torch.Tensor:
        arguments = noise_level.float().unsqueeze(1) * self.frequencies.unsqueeze(0)
        features = torch.cat((arguments.sin(), arguments.cos()), dim=1)
        return self.projection(features)


class ConditionedResidualBlock(nn.Module):
    """Residual block with scale-and-shift noise conditioning."""

    def __init__(
        self, in_channels: int, out_channels: int, embedding_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.embedding = nn.Linear(embedding_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.embedding(F.silu(embedding)).chunk(2, dim=1)
        x = self.norm2(x)
        x = x * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        x = self.conv2(self.dropout(F.silu(x)))
        return (x + residual) / math.sqrt(2.0)


class SpatialSelfAttention(nn.Module):
    """Memory-efficient self-attention used only at the bottleneck."""

    def __init__(self, channels: int, heads: int = 8) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("attention channels must be divisible by heads")
        self.heads = heads
        self.head_dim = channels // heads
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(
            batch, 3, self.heads, self.head_dim, height * width
        )
        query, key, value = qkv.unbind(dim=1)
        query = query.transpose(-2, -1)
        key = key.transpose(-2, -1)
        value = value.transpose(-2, -1)
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(-2, -1).reshape(batch, channels, height, width)
        return (x + self.output(attended)) / math.sqrt(2.0)


class ConditionalUNet(nn.Module):
    """Compact U-Net denoiser for three-channel mask conditioning."""

    def __init__(
        self,
        widths: Sequence[int] = (48, 96, 192, 256),
        blocks_per_level: int = 2,
        dropout: float = 0.05,
        attention: bool = True,
    ) -> None:
        super().__init__()
        widths = tuple(int(width) for width in widths)
        if len(widths) != 4:
            raise ValueError("exactly four resolution widths are required")
        if blocks_per_level != 2:
            raise ValueError(
                "this implementation requires two residual blocks per level"
            )
        self.widths = widths
        self.input = nn.Conv2d(3, widths[0], 3, padding=1)
        self.noise_embedding = FourierNoiseEmbedding(widths[0])
        embedding_dim = self.noise_embedding.output_dim

        self.encoder_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current = widths[0]
        for level, width in enumerate(widths[:-1]):
            self.encoder_blocks.append(
                nn.ModuleList(
                    (
                        ConditionedResidualBlock(
                            current, width, embedding_dim, dropout
                        ),
                        ConditionedResidualBlock(width, width, embedding_dim, dropout),
                    )
                )
            )
            self.downsamples.append(
                nn.Conv2d(width, widths[level + 1], 3, stride=2, padding=1)
            )
            current = widths[level + 1]

        self.middle = nn.ModuleList(
            (
                ConditionedResidualBlock(current, widths[-1], embedding_dim, dropout),
                ConditionedResidualBlock(
                    widths[-1], widths[-1], embedding_dim, dropout
                ),
            )
        )
        self.attention = (
            SpatialSelfAttention(widths[-1]) if attention else nn.Identity()
        )

        self.upsample_convs = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        current = widths[-1]
        for width in reversed(widths[:-1]):
            self.upsample_convs.append(nn.Conv2d(current, width, 3, padding=1))
            self.decoder_blocks.append(
                nn.ModuleList(
                    (
                        ConditionedResidualBlock(
                            width * 2, width, embedding_dim, dropout
                        ),
                        ConditionedResidualBlock(width, width, embedding_dim, dropout),
                    )
                )
            )
            current = width

        self.output_norm = nn.GroupNorm(_group_count(widths[0]), widths[0])
        self.output = nn.Conv2d(widths[0], 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor, noise_level: torch.Tensor) -> torch.Tensor:
        embedding = self.noise_embedding(noise_level)
        x = self.input(x)
        skips: list[torch.Tensor] = []
        for blocks, downsample in zip(
            self.encoder_blocks, self.downsamples, strict=True
        ):
            for block in blocks:
                x = block(x, embedding)
            skips.append(x)
            x = downsample(x)

        for index, block in enumerate(self.middle):
            x = block(x, embedding)
            if index == 0:
                x = self.attention(x)

        for upsample, blocks, skip in zip(
            self.upsample_convs, self.decoder_blocks, reversed(skips), strict=True
        ):
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = upsample(x)
            x = torch.cat((x, skip), dim=1)
            for block in blocks:
                x = block(x, embedding)
        return self.output(F.silu(self.output_norm(x)))


@dataclass(frozen=True)
class EDMConfig:
    widths: tuple[int, int, int, int] = (48, 96, 192, 256)
    blocks_per_level: int = 2
    dropout: float = 0.05
    attention: bool = True
    sigma_data: float = 0.35
    p_mean: float = -1.2
    p_std: float = 1.2
    sigma_min: float = 0.002
    sigma_max_train: float = 10.0


class MicroscopyEDM(nn.Module):
    """EDM wrapper with mask-aware training, denoising, and Heun sampling."""

    downsampling_factor = 8

    def __init__(self, config: EDMConfig | None = None) -> None:
        super().__init__()
        self.config = config or EDMConfig()
        self.network = ConditionalUNet(
            widths=self.config.widths,
            blocks_per_level=self.config.blocks_per_level,
            dropout=self.config.dropout,
            attention=self.config.attention,
        )

    @property
    def config_dict(self) -> dict[str, object]:
        return asdict(self.config)

    @staticmethod
    def to_model_space(image: torch.Tensor) -> torch.Tensor:
        return image * 2.0 - 1.0

    @staticmethod
    def to_image_space(image: torch.Tensor) -> torch.Tensor:
        return (image + 1.0) * 0.5

    @classmethod
    def _padding(cls, height: int, width: int) -> tuple[int, int, int, int]:
        add_height = (-height) % cls.downsampling_factor
        add_width = (-width) % cls.downsampling_factor
        top = add_height // 2
        bottom = add_height - top
        left = add_width // 2
        right = add_width - left
        return left, right, top, bottom

    @classmethod
    def _pad(
        cls, tensor: torch.Tensor, padding: tuple[int, int, int, int]
    ) -> torch.Tensor:
        return F.pad(tensor, padding, mode="reflect") if any(padding) else tensor

    @staticmethod
    def _crop(tensor: torch.Tensor, padding: tuple[int, int, int, int]) -> torch.Tensor:
        left, right, top, bottom = padding
        height_end = tensor.shape[-2] - bottom if bottom else tensor.shape[-2]
        width_end = tensor.shape[-1] - right if right else tensor.shape[-1]
        return tensor[..., top:height_end, left:width_end]

    @staticmethod
    def _validate_images(
        target: torch.Tensor, damaged: torch.Tensor, missing_mask: torch.Tensor
    ) -> None:
        if target.ndim != 4 or target.shape[1] != 1:
            raise ValueError(f"expected target [B,1,H,W], got {tuple(target.shape)}")
        if target.shape != damaged.shape or target.shape != missing_mask.shape:
            raise ValueError(
                "target, damaged, and missing_mask must have identical shapes"
            )
        missing_per_sample = missing_mask.flatten(1).sum(dim=1)
        if torch.any(missing_per_sample <= 0):
            raise ValueError("every sample must contain at least one missing pixel")

    def _denoise_padded(
        self,
        noisy: torch.Tensor,
        sigma: torch.Tensor | float,
        damaged: torch.Tensor,
        missing_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch = noisy.shape[0]
        sigma_vector = _expand_sigma(sigma, batch, noisy.device)
        sigma_image = sigma_vector[:, None, None, None].to(noisy.dtype)
        sigma_data = torch.as_tensor(
            self.config.sigma_data, device=noisy.device, dtype=noisy.dtype
        )
        denominator = torch.sqrt(sigma_image.square() + sigma_data.square())
        c_in = denominator.reciprocal()
        c_skip = sigma_data.square() / denominator.square()
        c_out = sigma_image * sigma_data / denominator
        c_noise = sigma_vector.clamp_min(self.config.sigma_min).log() / 4.0
        network_input = torch.cat((c_in * noisy, damaged, missing_mask), dim=1)
        prediction = self.network(network_input, c_noise)
        return c_skip * noisy + c_out * prediction

    def denoise(
        self,
        noisy: torch.Tensor,
        sigma: torch.Tensor | float,
        damaged: torch.Tensor,
        missing_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Denoise a model-space state and return a model-space estimate.

        ``noisy`` and ``damaged`` must already be in the internal ``[-1, 1]``
        convention.  The spatial dimensions may be the original 200x300 shape;
        padding and cropping are handled here.
        """
        if noisy.shape != damaged.shape or noisy.shape != missing_mask.shape:
            raise ValueError(
                "noisy, damaged, and missing_mask must have identical shapes"
            )
        padding = self._padding(*noisy.shape[-2:])
        result = self._denoise_padded(
            self._pad(noisy, padding),
            sigma,
            self._pad(damaged, padding),
            self._pad(missing_mask, padding),
        )
        return self._crop(result, padding)

    def training_loss(
        self,
        target: torch.Tensor,
        damaged: torch.Tensor,
        missing_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-sample-normalized, mask-restricted EDM loss."""
        self._validate_images(target, damaged, missing_mask)
        padding = self._padding(*target.shape[-2:])
        target = self._pad(self.to_model_space(target), padding)
        damaged = self._pad(self.to_model_space(damaged), padding)
        missing_mask = self._pad(missing_mask.float(), padding)

        batch = target.shape[0]
        log_sigma = (
            torch.randn(batch, device=target.device) * self.config.p_std
            + self.config.p_mean
        )
        sigma = log_sigma.exp().clamp(
            self.config.sigma_min, self.config.sigma_max_train
        )
        sigma_image = sigma[:, None, None, None].to(target.dtype)
        noisy = target + missing_mask * sigma_image * torch.randn_like(target)
        denoised = self._denoise_padded(noisy, sigma, damaged, missing_mask)

        # Padding is an architectural detail and must not add duplicated edge
        # pixels to the scientific objective.
        denoised = self._crop(denoised, padding)
        target = self._crop(target, padding)
        missing_mask = self._crop(missing_mask, padding)
        squared_error = (denoised - target).float().square() * missing_mask.float()
        per_sample = squared_error.flatten(1).sum(dim=1) / missing_mask.float().flatten(
            1
        ).sum(dim=1).clamp_min(1.0)
        sigma_data = self.config.sigma_data
        weight = (sigma.square() + sigma_data**2) / ((sigma * sigma_data).square())
        return (weight * per_sample).mean()

    @staticmethod
    def karras_schedule(
        steps: int,
        sigma_min: float,
        sigma_max: float,
        rho: float,
        device: torch.device,
    ) -> torch.Tensor:
        if steps < 2:
            raise ValueError("steps must be at least 2")
        if not 0 < sigma_min < sigma_max:
            raise ValueError("sigma bounds must satisfy 0 < sigma_min < sigma_max")
        ramp = torch.linspace(0.0, 1.0, steps, device=device, dtype=torch.float64)
        min_root = sigma_min ** (1.0 / rho)
        max_root = sigma_max ** (1.0 / rho)
        sigmas = (max_root + ramp * (min_root - max_root)).pow(rho)
        return torch.cat((sigmas, sigmas.new_zeros(1)))

    @torch.no_grad()
    def sample(
        self,
        damaged: torch.Tensor,
        missing_mask: torch.Tensor,
        steps: int = 24,
        seeds: Sequence[int] | int = (0,),
        sigma_min: float | None = None,
        sigma_max: float = 5.0,
        rho: float = 7.0,
    ) -> torch.Tensor:
        """Generate samples shaped ``[S,B,1,H,W]`` in image space ``[0,1]``."""
        if (
            damaged.ndim != 4
            or damaged.shape[1] != 1
            or damaged.shape != missing_mask.shape
        ):
            raise ValueError("damaged and missing_mask must have shape [B,1,H,W]")
        if isinstance(seeds, int):
            seeds = (seeds,)
        seeds = tuple(int(seed) for seed in seeds)
        if not seeds:
            raise ValueError("at least one seed is required")

        padding = self._padding(*damaged.shape[-2:])
        damaged_model = self._pad(self.to_model_space(damaged), padding)
        missing = self._pad(missing_mask.float(), padding)
        observed = 1.0 - missing
        sigma_min = self.config.sigma_min if sigma_min is None else sigma_min
        sigmas = self.karras_schedule(steps, sigma_min, sigma_max, rho, damaged.device)
        outputs: list[torch.Tensor] = []

        for seed in seeds:
            generator = torch.Generator(device=damaged.device).manual_seed(seed)
            noise = torch.randn(
                damaged_model.shape,
                device=damaged.device,
                dtype=damaged_model.dtype,
                generator=generator,
            )
            state = observed * damaged_model + missing * (float(sigma_max) * noise)

            for index in range(len(sigmas) - 1):
                sigma = sigmas[index].float()
                next_sigma = sigmas[index + 1].float()
                denoised = self._denoise_padded(state, sigma, damaged_model, missing)
                derivative = (state - denoised) / sigma
                euler = state + (next_sigma - sigma) * derivative
                euler = observed * damaged_model + missing * euler

                if next_sigma > 0:
                    next_denoised = self._denoise_padded(
                        euler, next_sigma, damaged_model, missing
                    )
                    next_derivative = (euler - next_denoised) / next_sigma
                    state = (
                        state
                        + (next_sigma - sigma) * (derivative + next_derivative) * 0.5
                    )
                    state = observed * damaged_model + missing * state
                else:
                    state = euler

            state = observed * damaged_model + missing * state
            image = self.to_image_space(self._crop(state, padding)).clamp(0.0, 1.0)
            image = (1.0 - missing_mask) * damaged + missing_mask * image
            outputs.append(image)
        return torch.stack(outputs, dim=0)


def model_from_config(config: dict[str, object]) -> MicroscopyEDM:
    """Construct a model from a checkpoint-safe configuration mapping."""
    values = dict(config)
    if "widths" in values:
        values["widths"] = tuple(values["widths"])
    return MicroscopyEDM(EDMConfig(**values))
