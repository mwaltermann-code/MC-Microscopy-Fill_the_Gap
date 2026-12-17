"""Quick CPU tests for the loss terms and the beta and learning-rate schedules."""

from __future__ import annotations

import math

import pytest
import torch

from training.losses import (
    beta_at,
    compute_loss,
    interval_factor,
    kl_diag_gaussians,
    masked_mse,
    masked_nll,
)
from training.train import lr_factor


def batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random target ``[2, 1, 8, 12]`` and a missing mask with about half the pixels."""
    generator = torch.Generator().manual_seed(seed)
    target = torch.rand(2, 1, 8, 12, generator=generator)
    missing = (torch.rand(2, 1, 8, 12, generator=generator) < 0.5).float()
    return target, missing


def prob_output(target: torch.Tensor, seed: int = 1) -> dict[str, torch.Tensor]:
    """A fake prob-mode output whose tensors require gradients."""
    generator = torch.Generator().manual_seed(seed)

    def leaf(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).requires_grad_()

    return {
        "mean": leaf(*target.shape),
        "logvar": leaf(*target.shape),
        "prior_mu": leaf(2, 3),
        "prior_log_sigma": leaf(2, 3),
        "post_mu": leaf(2, 3),
        "post_log_sigma": leaf(2, 3),
    }


@pytest.mark.parametrize("mode", ["mean", "gaussian", "prob"])
def test_loss_ignores_measured_pixels(mode: str) -> None:
    """Mean and log-variance get zero gradient on measured pixels, non-zero on missing ones."""
    target, missing = batch()
    out = prob_output(target)
    if mode == "mean":
        out["logvar"] = None
    terms = compute_loss(mode, out, target, missing, lambda_nll=1.0, beta=1.0)
    terms["loss"].backward()
    keys = ["mean"] + ([] if mode == "mean" else ["logvar"])
    for key in keys:
        grad = out[key].grad
        assert torch.all(grad[missing == 0] == 0)
        assert torch.any(grad[missing == 1] != 0)


def test_nll_does_not_train_the_mean() -> None:
    """In gaussian mode the mean gradient comes from the MSE alone."""
    target, missing = batch()
    out = prob_output(target)
    compute_loss("gaussian", out, target, missing, 1.0, 0.0)["loss"].backward()
    with_nll = out["mean"].grad.clone()
    out["mean"].grad = None
    masked_mse(out["mean"], target, missing).backward()
    assert torch.allclose(with_nll, out["mean"].grad)


def test_kl_zero_for_identical_distributions() -> None:
    """KL(q || q) = 0."""
    mu = torch.randn(4, 6)
    log_sigma = torch.randn(4, 6)
    assert torch.allclose(
        kl_diag_gaussians(mu, log_sigma, mu, log_sigma), torch.zeros(4)
    )


def test_kl_matches_monte_carlo() -> None:
    """The closed form agrees with a Monte-Carlo estimate of E_q[log q - log p]."""
    generator = torch.Generator().manual_seed(3)
    mu_q, mu_p = (
        torch.randn(1, 4, generator=generator),
        torch.randn(1, 4, generator=generator),
    )
    ls_q = 0.3 * torch.randn(1, 4, generator=generator)
    ls_p = 0.3 * torch.randn(1, 4, generator=generator)
    q = torch.distributions.Normal(mu_q, ls_q.exp())
    p = torch.distributions.Normal(mu_p, ls_p.exp())
    z = q.sample((200_000,))
    estimate = (q.log_prob(z) - p.log_prob(z)).sum(-1).mean()
    exact = kl_diag_gaussians(mu_q, ls_q, mu_p, ls_p)[0]
    assert float(exact) == pytest.approx(float(estimate), abs=0.02)


def test_kl_term_scaled_by_missing_pixels() -> None:
    """beta_kl = beta * mean over images of KL / N_missing."""
    target, missing = batch()
    out = prob_output(target)
    terms = compute_loss("prob", out, target, missing, 1.0, beta=0.5)
    kl = kl_diag_gaussians(
        out["post_mu"], out["post_log_sigma"], out["prior_mu"], out["prior_log_sigma"]
    )
    expected = 0.5 * (kl / missing.flatten(1).sum(1)).mean()
    assert torch.allclose(terms["beta_kl"], expected)


def test_prob_without_posterior_fails() -> None:
    """The prob loss needs posterior parameters."""
    target, missing = batch()
    out = prob_output(target)
    del out["post_mu"]
    with pytest.raises(ValueError, match="posterior"):
        compute_loss("prob", out, target, missing, 1.0, 1.0)


def test_beta_warmup() -> None:
    """Linear rise to beta over the warm-up, constant after; no warm-up gives beta at once."""
    assert beta_at(0.0, 1.0, 5) == 0.0
    assert beta_at(2.5, 1.0, 5) == pytest.approx(0.5)
    assert beta_at(7.0, 1.0, 5) == 1.0
    assert beta_at(0.0, 0.3, 0) == 0.3


def test_lr_factor_warmup_and_cosine() -> None:
    """Warm-up rises to 1, cosine falls to 0 at the end."""
    assert lr_factor(0, 10, 100) == pytest.approx(0.1)
    assert lr_factor(9, 10, 100) == pytest.approx(1.0)
    assert lr_factor(10, 10, 100) == pytest.approx(1.0)
    assert lr_factor(55, 10, 100) == pytest.approx(0.5)
    assert lr_factor(100, 10, 100) == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(lr_factor(200, 10, 100))


@pytest.mark.parametrize(
    ("likelihood", "factor"), [("gaussian", 1.0), ("laplace", 2.0)]
)
def test_nll_minimum_at_expected_variance(likelihood: str, factor: float) -> None:
    """For one pixel the NLL is minimal at var = error^2 (gaussian) or 2 error^2 (laplace)."""
    error = 0.3
    target = torch.full((1, 1, 1, 1), error)
    mean = torch.zeros_like(target)
    missing = torch.ones_like(target)
    grid = torch.linspace(-8.0, 2.0, 2001)
    values = torch.stack([
        masked_nll(mean, torch.full_like(target, lv), target, missing, likelihood)
        for lv in grid
    ])  # fmt: skip
    best = float(torch.exp(grid[values.argmin()]))
    assert best == pytest.approx(factor * error**2, rel=0.02)


def test_laplace_nll_matches_log_density() -> None:
    """The Laplace NLL equals -log p(y) of torch's Laplace up to the constant 0.5 log 2."""
    target, missing = batch()
    generator = torch.Generator().manual_seed(5)
    mean = torch.rand(target.shape, generator=generator)
    logvar = torch.randn(target.shape, generator=generator) - 3.0
    scale = torch.exp(0.5 * logvar) / math.sqrt(2.0)
    reference = -torch.distributions.Laplace(mean, scale).log_prob(target)
    expected = (
        (reference * missing).sum() / missing.sum()
        - math.log(2.0)
        + 0.5 * math.log(2.0)
    )
    got = masked_nll(mean, logvar, target, missing, "laplace")
    assert float(got) == pytest.approx(float(expected), rel=1e-5)


@pytest.mark.parametrize("likelihood", ["gaussian", "laplace"])
def test_interval_factor_covers_level(likelihood: str) -> None:
    """mu +- k * std holds 90 % of draws from the matching unit-variance distribution."""
    generator = torch.Generator().manual_seed(0)
    if likelihood == "gaussian":
        draws = torch.randn(400_000, generator=generator)
    else:
        uniform = torch.rand(400_000, generator=generator) - 0.5
        draws = -torch.sign(uniform) * torch.log1p(-2 * uniform.abs()) / math.sqrt(2.0)
    assert float(draws.std()) == pytest.approx(1.0, rel=0.01)
    share = float((draws.abs() <= interval_factor(likelihood, 0.9)).float().mean())
    assert share == pytest.approx(0.9, abs=0.003)


def test_unknown_likelihood_fails() -> None:
    """A typo in the likelihood fails instead of silently using the Gaussian."""
    target, missing = batch()
    with pytest.raises(ValueError, match="likelihood"):
        masked_nll(target, target, target, missing, "cauchy")
    with pytest.raises(ValueError, match="likelihood"):
        interval_factor("cauchy", 0.9)
