"""U-Net for inpainting SICM height maps, with three output modes.

One network class covers the accuracy baseline, the fallback and the main model:

- ``mean``: the U-Net predicts the mean of the missing pixels (1 output channel).
- ``gaussian``: mean and log-variance per pixel (2 channels, aleatoric uncertainty).
- ``prob``: probabilistic U-Net (Kohl et al. 2018, "A Probabilistic U-Net for Segmentation of
  Ambiguous Images"). A prior net maps the input, and a posterior net the input plus the
  target, to a diagonal Gaussian over a global latent vector z. A sample of z is tiled over the
  image and combined with the U-Net features by 1x1 convolutions (Fcomb), which output mean and
  log-variance. In training z comes from the posterior, at inference from the prior.

Input ``[B, 2, H, W]`` (damaged image, observed mask), values in [0, 1]. The image is reflect
padded to a multiple of 2**n_down (200x300 -> 208x304 for 4 downsamplings) and cropped back
before output, so outputs are ``[B, 1, H, W]``. The mean head is linear (no sigmoid) and runs
in float32 also under autocast.

Variance head (``gaussian`` and ``prob``), set by ``variance_head``:

- ``detached``: a second Fcomb with its own weights predicts the log-variance from the U-Net
  features and z with the gradient stopped. The NLL then trains only this head; the U-Net, the
  mean head and the latent nets get their gradients from the MSE (and KL) alone, so the mean
  learns as in ``mean`` mode.
- ``shared``: one Fcomb outputs mean and log-variance, so the NLL gradient also reaches the
  U-Net and the latent nets.

The design of prior, posterior and Fcomb follows stefanknegt/Probabilistic-Unet-Pytorch
(Apache-2.0); the code here is written new.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

MODES = ("mean", "gaussian", "prob")
VARIANCE_HEADS = ("detached", "shared")
# Model configs written before ``variance_head`` existed used the shared head.
LEGACY_VARIANCE_HEAD = "shared"
CLAMP_MODES = ("hard", "soft")
# Model configs written before ``logvar_clamp_mode`` existed used the hard clamp.
LEGACY_CLAMP_MODE = "hard"


def soft_clamp(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Smooth version of ``x.clamp(low, high)`` whose gradient is never zero.

    ``low + softplus(x - low)`` bounds from below, then ``high - softplus(high - y)`` from
    above. Far from the bounds the result equals ``x``; at a bound it deviates by up to
    log 2. A hard clamp passes no gradient outside the range, so a head that starts above
    the upper bound would never learn.
    """
    y = low + F.softplus(x - low)
    return high - F.softplus(high - y)


class ConvBlock(nn.Sequential):
    """Two times (3x3 convolution, GroupNorm, SiLU).

    Parameters
    ----------
    in_channels, out_channels : int
        Channel numbers.
    norm_groups : int
        Groups of the GroupNorm; must divide ``out_channels``.
    """

    def __init__(self, in_channels: int, out_channels: int, norm_groups: int) -> None:
        if out_channels % norm_groups:
            raise ValueError(
                f"norm_groups={norm_groups} must divide channels={out_channels}"
            )
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(norm_groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(norm_groups, out_channels),
            nn.SiLU(),
        )


class UNet(nn.Module):
    """U-Net feature extractor: max-pool downsampling, bilinear upsampling, skips.

    Parameters
    ----------
    in_channels : int
        Input channels.
    channels : list of int
        Channels of the encoder levels; one downsampling after each level.
    bottleneck : int
        Channels at the lowest resolution.
    norm_groups : int
        GroupNorm groups.

    Notes
    -----
    Output: features ``[B, channels[0], H, W]``; H and W must be divisible by
    ``2 ** len(channels)``.
    """

    def __init__(
        self, in_channels: int, channels: list[int], bottleneck: int, norm_groups: int
    ) -> None:
        super().__init__()
        self.down = nn.ModuleList()
        previous = in_channels
        for width in channels:
            self.down.append(ConvBlock(previous, width, norm_groups))
            previous = width
        self.bottleneck = ConvBlock(previous, bottleneck, norm_groups)
        self.up = nn.ModuleList()
        previous = bottleneck
        for width in reversed(channels):
            self.up.append(ConvBlock(previous + width, width, norm_groups))
            previous = width
        self.out_channels = channels[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the feature map of the last decoder level.

        Parameters
        ----------
        x : torch.Tensor
            Padded input ``[B, C, H, W]``.

        Returns
        -------
        torch.Tensor
            Features ``[B, channels[0], H, W]``.
        """
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for block, skip in zip(self.up, reversed(skips), strict=True):
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = block(torch.cat((x, skip), dim=1))
        return x


class LatentEncoder(nn.Module):
    """Maps an image stack to a diagonal Gaussian over the latent vector.

    Each level is a ConvBlock followed by 2x max-pooling; then a global mean over space and a
    1x1 convolution give the mean and log-sigma of z.

    Parameters
    ----------
    in_channels : int
        Input channels (2 for the prior, 3 for the posterior).
    channels : list of int
        Channels of the levels.
    latent_dim : int
        Dimension of z.
    norm_groups : int
        GroupNorm groups.
    log_sigma_clamp : tuple of float
        Range of log-sigma, for stability.
    """

    def __init__(
        self,
        in_channels: int,
        channels: list[int],
        latent_dim: int,
        norm_groups: int,
        log_sigma_clamp: tuple[float, float],
    ) -> None:
        super().__init__()
        blocks = []
        previous = in_channels
        for width in channels:
            blocks.append(ConvBlock(previous, width, norm_groups))
            previous = width
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv2d(previous, 2 * latent_dim, 1)
        self.log_sigma_clamp = log_sigma_clamp

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean and log-sigma of z.

        Parameters
        ----------
        x : torch.Tensor
            Padded input ``[B, C, H, W]``.

        Returns
        -------
        mu, log_sigma : torch.Tensor
            Each ``[B, latent_dim]``.
        """
        for block in self.blocks:
            x = F.max_pool2d(block(x), 2)
        x = self.head(x.mean(dim=(2, 3), keepdim=True)).flatten(1)
        mu, log_sigma = x.chunk(2, dim=1)
        return mu, log_sigma.clamp(*self.log_sigma_clamp)


class FComb(nn.Module):
    """1x1-convolution head on U-Net features, optionally with a tiled latent vector.

    Parameters
    ----------
    feature_channels : int
        Channels of the U-Net features.
    latent_dim : int
        Dimension of z (0: no latent input).
    layers : int
        Number of hidden 1x1 convolutions (each followed by SiLU).
    width : int
        Channels of the hidden layers.
    out_channels : int
        1 (mean) or 2 (mean and log-variance).
    """

    def __init__(
        self,
        feature_channels: int,
        latent_dim: int,
        layers: int,
        width: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        hidden: list[nn.Module] = []
        previous = feature_channels + latent_dim
        for _ in range(layers):
            hidden += [nn.Conv2d(previous, width, 1), nn.SiLU()]
            previous = width
        self.hidden = nn.Sequential(*hidden)
        self.out = nn.Conv2d(previous, out_channels, 1)

    def forward(self, features: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
        """Combine features with z and return the raw output channels.

        Parameters
        ----------
        features : torch.Tensor
            ``[B, C, H, W]``.
        z : torch.Tensor or None
            ``[B, latent_dim]``, tiled over H and W; None without latent input.

        Returns
        -------
        torch.Tensor
            ``[B, out_channels, H, W]``.
        """
        if z is not None:
            tiled = z[:, :, None, None].expand(-1, -1, *features.shape[-2:])
            features = torch.cat((features, tiled.to(features.dtype)), dim=1)
        return self.out(self.hidden(features))


def pad_amounts(height: int, width: int, multiple: int) -> tuple[int, int, int, int]:
    """Padding (left, right, top, bottom) that makes H and W multiples of ``multiple``.

    Parameters
    ----------
    height, width : int
        Image size.
    multiple : int
        Required divisor.

    Returns
    -------
    tuple of int
        Amounts in the order used by ``torch.nn.functional.pad``; split as evenly as possible.
    """
    pad_h = -height % multiple
    pad_w = -width % multiple
    return (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)


class ProbUNet(nn.Module):
    """U-Net inpainting model in mode ``mean``, ``gaussian`` or ``prob``.

    Parameters
    ----------
    mode : {"mean", "gaussian", "prob"}
        Output mode, see the module docstring.
    channels : list of int
        U-Net encoder channels; ``len(channels)`` downsamplings.
    bottleneck : int
        Bottleneck channels.
    norm_groups : int
        GroupNorm groups.
    latent_dim : int
        Dimension of z (``prob`` mode only).
    latent_channels : list of int
        Channels of the prior and posterior encoders (``prob`` mode only).
    fcomb_layers, fcomb_width : int
        Hidden 1x1 layers of the output head and their width.
    logvar_clamp : tuple of float
        Range of the predicted log-variance.
    log_sigma_clamp : tuple of float
        Range of log-sigma of prior and posterior.
    variance_head : {"detached", "shared"}
        How the log-variance is predicted, see the module docstring. Ignored in ``mean`` mode.
    in_channels : int
        Input channels (masked image and mask).
    logvar_clamp_mode : {"hard", "soft"}
        How ``logvar_clamp`` is applied: ``torch.clamp`` or :func:`soft_clamp`. ``soft``
        also starts the log-variance output bias at the upper bound minus 2.
    in_channels : int
        Input channels (damaged image, observed mask).
    """

    def __init__(
        self,
        mode: str,
        channels: list[int],
        bottleneck: int,
        norm_groups: int,
        latent_dim: int,
        latent_channels: list[int],
        fcomb_layers: int,
        fcomb_width: int,
        logvar_clamp: tuple[float, float],
        log_sigma_clamp: tuple[float, float],
        variance_head: str = "detached",
        in_channels: int = 2,
        logvar_clamp_mode: str = "hard",
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if variance_head not in VARIANCE_HEADS:
            raise ValueError(
                f"variance_head must be one of {VARIANCE_HEADS}, got {variance_head!r}"
            )
        if logvar_clamp_mode not in CLAMP_MODES:
            raise ValueError(
                f"logvar_clamp_mode must be one of {CLAMP_MODES}, "
                f"got {logvar_clamp_mode!r}"
            )
        self.logvar_clamp_mode = logvar_clamp_mode
        if mode == "prob" and latent_dim < 1:
            raise ValueError("prob mode needs latent_dim >= 1")
        self.mode = mode
        self.multiple = 2 ** len(channels)
        self.logvar_clamp = (float(logvar_clamp[0]), float(logvar_clamp[1]))
        self.unet = UNet(in_channels, list(channels), bottleneck, norm_groups)
        self.latent_dim = latent_dim if mode == "prob" else 0
        if mode == "prob":
            if 2 ** len(latent_channels) > self.multiple:
                raise ValueError(
                    "latent encoders may not downsample more than the U-Net"
                )
            clamp = (float(log_sigma_clamp[0]), float(log_sigma_clamp[1]))
            self.prior_net = LatentEncoder(
                in_channels, list(latent_channels), latent_dim, norm_groups, clamp
            )
            self.posterior_net = LatentEncoder(
                in_channels + 1, list(latent_channels), latent_dim, norm_groups, clamp
            )
        separate = mode != "mean" and variance_head == "detached"
        shared = mode != "mean" and variance_head == "shared"
        self.fcomb = FComb(
            self.unet.out_channels,
            self.latent_dim,
            fcomb_layers,
            fcomb_width,
            2 if shared else 1,
        )
        self.var_fcomb = (
            FComb(self.unet.out_channels, self.latent_dim, fcomb_layers, fcomb_width, 1)
            if separate
            else None
        )
        if logvar_clamp_mode == "soft" and mode != "mean":
            # Start the log-variance inside the range (upper bound - 2), not at ~0: above
            # the bound even the soft clamp passes only a few % of the gradient, and the
            # head would need thousands of steps to get down. Hard mode keeps the old init.
            with torch.no_grad():
                bias = (self.var_fcomb if separate else self.fcomb).out.bias
                bias[-1] = self.logvar_clamp[1] - 2.0

    @classmethod
    def from_config(cls, model_config: dict[str, Any]) -> ProbUNet:
        """Build the model from the ``model`` section of a config.

        Parameters
        ----------
        model_config : dict
            The ``model`` section.

        Returns
        -------
        ProbUNet
            The model.
        """
        return cls(
            mode=model_config["mode"],
            channels=list(model_config["channels"]),
            bottleneck=int(model_config["bottleneck"]),
            norm_groups=int(model_config["norm_groups"]),
            latent_dim=int(model_config["latent_dim"]),
            latent_channels=list(model_config["latent_channels"]),
            fcomb_layers=int(model_config["fcomb_layers"]),
            fcomb_width=int(model_config["fcomb_width"]),
            logvar_clamp=tuple(model_config["logvar_clamp"]),
            log_sigma_clamp=tuple(model_config["log_sigma_clamp"]),
            variance_head=model_config.get("variance_head", LEGACY_VARIANCE_HEAD),
            logvar_clamp_mode=model_config.get("logvar_clamp_mode", LEGACY_CLAMP_MODE),
        )

    def _pad(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        """Reflect-pad to a multiple of the total downsampling factor."""
        pads = pad_amounts(x.shape[-2], x.shape[-1], self.multiple)
        return (F.pad(x, pads, mode="reflect") if any(pads) else x), pads

    @staticmethod
    def _crop(x: torch.Tensor, pads: tuple[int, int, int, int]) -> torch.Tensor:
        """Undo ``_pad``."""
        left, right, top, bottom = pads
        return x[..., top : x.shape[-2] - bottom, left : x.shape[-1] - right]

    def _head(
        self,
        features: torch.Tensor,
        z: torch.Tensor | None,
        pads: tuple[int, int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply Fcomb in float32, crop, and split into mean and clamped log-variance.

        The head runs outside autocast: bf16 would round the mean to steps of about 0.002,
        comparable to the smallest predicted std. With a separate variance head, its inputs
        are detached so that the NLL does not train the U-Net or the latent nets.
        """
        with torch.autocast(features.device.type, enabled=False):
            features = features.float()
            z = None if z is None else z.float()
            out = self.fcomb(features, z)
            if self.var_fcomb is not None:
                logvar = self.var_fcomb(
                    features.detach(), None if z is None else z.detach()
                )
            else:
                logvar = out[:, 1:2] if self.mode != "mean" else None
        mean = self._crop(out[:, :1], pads)
        if logvar is None:
            return mean, None
        logvar = self._crop(logvar, pads)
        if self.logvar_clamp_mode == "soft":
            return mean, soft_clamp(logvar.float(), *self.logvar_clamp)
        return mean, logvar.clamp(*self.logvar_clamp)

    @staticmethod
    def _draw(
        mu: torch.Tensor, log_sigma: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        """Reparameterised sample z = mu + sigma * eps."""
        eps = torch.randn(
            mu.shape, generator=generator, device=mu.device, dtype=mu.dtype
        )
        return mu + torch.exp(log_sigma) * eps

    def forward(
        self,
        x: torch.Tensor,
        target: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Predict mean (and log-variance) for one draw of z.

        Parameters
        ----------
        x : torch.Tensor
            Input ``[B, 2, H, W]``.
        target : torch.Tensor, optional
            Clean image ``[B, 1, H, W]``. In ``prob`` mode, if given, z is drawn from the
            posterior (training); otherwise from the prior. Ignored in the other modes.
        generator : torch.Generator, optional
            Random generator for z (on the device of ``x``).

        Returns
        -------
        dict
            ``mean`` ``[B, 1, H, W]``; ``logvar`` ``[B, 1, H, W]`` or None in ``mean`` mode;
            in ``prob`` mode also ``prior_mu``, ``prior_log_sigma``, ``z`` and, with a target,
            ``post_mu``, ``post_log_sigma`` (each ``[B, latent_dim]``).
        """
        padded, pads = self._pad(x)
        features = self.unet(padded)
        result: dict[str, torch.Tensor | None] = {}
        z = None
        if self.mode == "prob":
            prior_mu, prior_log_sigma = self.prior_net(padded)
            result.update(prior_mu=prior_mu, prior_log_sigma=prior_log_sigma)
            if target is not None:
                padded_target, _ = self._pad(target)
                post_mu, post_log_sigma = self.posterior_net(
                    torch.cat((padded, padded_target), dim=1)
                )
                result.update(post_mu=post_mu, post_log_sigma=post_log_sigma)
                z = self._draw(post_mu, post_log_sigma, generator)
            else:
                z = self._draw(prior_mu, prior_log_sigma, generator)
            result["z"] = z
        result["mean"], result["logvar"] = self._head(features, z, pads)
        return result

    @torch.no_grad()
    def sample(
        self, x: torch.Tensor, n_samples: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draw predictions with z from the prior; U-Net features are computed once.

        Parameters
        ----------
        x : torch.Tensor
            Input ``[B, 2, H, W]``.
        n_samples : int
            Number of z samples K (``prob`` mode). The other modes are deterministic and
            return K = 1 whatever is asked.
        generator : torch.Generator, optional
            Random generator for z (on the device of ``x``).

        Returns
        -------
        means : torch.Tensor
            ``[K, B, 1, H, W]``.
        logvars : torch.Tensor or None
            ``[K, B, 1, H, W]``; None in ``mean`` mode.
        """
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        padded, pads = self._pad(x)
        features = self.unet(padded)
        if self.mode != "prob":
            mean, logvar = self._head(features, None, pads)
            return mean[None], (None if logvar is None else logvar[None])
        prior_mu, prior_log_sigma = self.prior_net(padded)
        means, logvars = [], []
        for _ in range(n_samples):
            z = self._draw(prior_mu, prior_log_sigma, generator)
            mean, logvar = self._head(features, z, pads)
            means.append(mean)
            logvars.append(logvar)
        return torch.stack(means), torch.stack(logvars)
