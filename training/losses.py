"""Loss terms for inpainting with the U-Net in modes ``mean``, ``gaussian`` and ``prob``.

All pixel terms use only the missing pixels (``missing_mask == 1``) and are averaged per
missing pixel of the batch; the model output is already cropped to the image size. Everything
is computed in float32, also when the forward pass ran under bf16 autocast.

- ``mean``:     L = MSE
- ``gaussian``: L = MSE + lambda_nll * NLL(y | mu.detach(), logvar), where the NLL is that of a
  Gaussian or a Laplace distribution (``likelihood``). The model output ``logvar`` is the log
  of the *variance* in both cases (Laplace: variance = 2 b^2), so std = exp(logvar / 2) means
  the same everywhere downstream.
- ``prob``:     L as ``gaussian`` (z from the posterior) + beta(t) * KL(q || p) / N_missing,
  where the KL is taken per image, divided by that image's number of missing pixels, and
  averaged over the batch. This puts the KL on the per-pixel scale of the NLL, so beta = 1
  corresponds to the ELBO.
"""

from __future__ import annotations

import math
import statistics

import torch

LIKELIHOODS = ("gaussian", "laplace")


def masked_mean(values: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
    """Mean of ``values`` over the missing pixels of the whole batch.

    Parameters
    ----------
    values : torch.Tensor
        Per-pixel values ``[B, 1, H, W]``.
    missing : torch.Tensor
        Mask ``[B, 1, H, W]``, 1 = missing.

    Returns
    -------
    torch.Tensor
        Scalar; 0 if no pixel is missing.
    """
    missing = missing.float()
    return (values.float() * missing).sum() / missing.sum().clamp_min(1.0)


def masked_mse(
    mean: torch.Tensor, target: torch.Tensor, missing: torch.Tensor
) -> torch.Tensor:
    """Mean squared error over the missing pixels.

    Parameters
    ----------
    mean, target : torch.Tensor
        Prediction and clean image ``[B, 1, H, W]``.
    missing : torch.Tensor
        Mask ``[B, 1, H, W]``, 1 = missing.

    Returns
    -------
    torch.Tensor
        Scalar.
    """
    return masked_mean((mean.float() - target.float()) ** 2, missing)


def masked_nll(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
    missing: torch.Tensor,
    likelihood: str = "gaussian",
) -> torch.Tensor:
    """Negative log-likelihood (without constants) over the missing pixels.

    ``logvar`` is the log-variance of the predictive distribution in both cases:

    - gaussian: ``NLL = 0.5 * logvar + 0.5 * (y - mu)^2 / exp(logvar)``
    - laplace:  scale ``b = sqrt(var / 2)``, ``NLL = log b + |y - mu| / b``
      ``= 0.5 * logvar + sqrt(2) * |y - mu| * exp(-logvar / 2)`` (constant -0.5 log 2 dropped)

    The caller decides whether ``mean`` is detached (it is, in training, so the NLL only trains
    the variance). The NLL minimum lies at var = (y - mu)^2 (gaussian) and var = 2 (y - mu)^2
    (laplace).

    Parameters
    ----------
    mean, logvar, target : torch.Tensor
        ``[B, 1, H, W]``.
    missing : torch.Tensor
        Mask ``[B, 1, H, W]``, 1 = missing.
    likelihood : {"gaussian", "laplace"}
        Distribution of the error.

    Returns
    -------
    torch.Tensor
        Scalar.

    Raises
    ------
    ValueError
        If ``likelihood`` is unknown.
    """
    logvar = logvar.float()
    error = target.float() - mean.float()
    if likelihood == "gaussian":
        nll = 0.5 * (logvar + error**2 * torch.exp(-logvar))
    elif likelihood == "laplace":
        nll = 0.5 * logvar + math.sqrt(2.0) * error.abs() * torch.exp(-0.5 * logvar)
    else:
        raise ValueError(f"likelihood must be one of {LIKELIHOODS}, got {likelihood!r}")
    return masked_mean(nll, missing)


def interval_factor(likelihood: str, level: float) -> float:
    """Half-width of the central ``level`` interval in units of the std.

    Gaussian: the normal quantile (0.9 -> 1.645). Laplace: ``-ln(1 - level) * b`` with
    ``b = std / sqrt(2)`` (0.9 -> 1.628).

    Parameters
    ----------
    likelihood : {"gaussian", "laplace"}
        Distribution of the error.
    level : float
        Nominal level in (0, 1).

    Returns
    -------
    float
        Factor k such that the interval is mu +- k * std.

    Raises
    ------
    ValueError
        If ``likelihood`` is unknown or ``level`` is outside (0, 1).
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    if likelihood == "gaussian":
        return statistics.NormalDist().inv_cdf(0.5 + level / 2)
    if likelihood == "laplace":
        return -math.log(1.0 - level) / math.sqrt(2.0)
    raise ValueError(f"likelihood must be one of {LIKELIHOODS}, got {likelihood!r}")


def kl_diag_gaussians(
    mu_q: torch.Tensor,
    log_sigma_q: torch.Tensor,
    mu_p: torch.Tensor,
    log_sigma_p: torch.Tensor,
) -> torch.Tensor:
    """KL(q || p) between diagonal Gaussians, summed over the latent dimensions.

    Parameters
    ----------
    mu_q, log_sigma_q, mu_p, log_sigma_p : torch.Tensor
        ``[B, D]``; sigma is the standard deviation.

    Returns
    -------
    torch.Tensor
        ``[B]``, KL per image in nats.
    """
    mu_q, log_sigma_q = mu_q.float(), log_sigma_q.float()
    mu_p, log_sigma_p = mu_p.float(), log_sigma_p.float()
    ratio = torch.exp(2.0 * (log_sigma_q - log_sigma_p))
    diff = (mu_q - mu_p) ** 2 * torch.exp(-2.0 * log_sigma_p)
    return (log_sigma_p - log_sigma_q + 0.5 * (ratio + diff - 1.0)).sum(dim=1)


def beta_at(epoch_progress: float, beta: float, warmup_epochs: float) -> float:
    """KL weight after a linear warm-up from 0 to ``beta``.

    Parameters
    ----------
    epoch_progress : float
        Training progress in epochs (fractional, e.g. 2.5 = middle of the third epoch).
    beta : float
        Final weight.
    warmup_epochs : float
        Length of the warm-up; 0 gives ``beta`` from the start.

    Returns
    -------
    float
        Current weight.
    """
    if warmup_epochs <= 0:
        return float(beta)
    return float(beta) * min(1.0, max(0.0, epoch_progress) / warmup_epochs)


def compute_loss(
    mode: str,
    out: dict[str, torch.Tensor | None],
    target: torch.Tensor,
    missing: torch.Tensor,
    lambda_nll: float,
    beta: float,
    likelihood: str = "gaussian",
) -> dict[str, torch.Tensor]:
    """Total loss and its terms for one batch.

    Parameters
    ----------
    mode : {"mean", "gaussian", "prob"}
        Model mode.
    out : dict
        Model output (``mean``, ``logvar``; in ``prob`` mode prior and posterior parameters).
    target : torch.Tensor
        Clean image ``[B, 1, H, W]``.
    missing : torch.Tensor
        Mask ``[B, 1, H, W]``, 1 = missing.
    lambda_nll : float
        Weight of the NLL term.
    beta : float
        Current KL weight.
    likelihood : {"gaussian", "laplace"}
        Distribution of the NLL term.

    Returns
    -------
    dict of torch.Tensor
        Scalars ``loss``, ``mse`` and, depending on the mode, ``nll``, ``kl`` (per image,
        nats, batch mean) and ``beta_kl`` (the weighted, per-pixel KL term in the loss).

    Raises
    ------
    ValueError
        If the output lacks a term the mode needs.
    """
    terms = {"mse": masked_mse(out["mean"], target, missing)}
    loss = terms["mse"]
    if mode in ("gaussian", "prob"):
        if out.get("logvar") is None:
            raise ValueError(f"mode {mode!r} needs a log-variance output")
        terms["nll"] = masked_nll(
            out["mean"].detach(), out["logvar"], target, missing, likelihood
        )
        loss = loss + lambda_nll * terms["nll"]
    if mode == "prob":
        if out.get("post_mu") is None:
            raise ValueError(
                "prob mode needs posterior parameters (call the model with target)"
            )
        kl = kl_diag_gaussians(
            out["post_mu"],
            out["post_log_sigma"],
            out["prior_mu"],
            out["prior_log_sigma"],
        )
        n_missing = missing.float().flatten(1).sum(dim=1).clamp_min(1.0)
        terms["kl"] = kl.mean()
        terms["beta_kl"] = beta * (kl / n_missing).mean()
        loss = loss + terms["beta_kl"]
    terms["loss"] = loss
    return terms
