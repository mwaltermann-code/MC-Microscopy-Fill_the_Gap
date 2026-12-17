"""Quick CPU tests for the U-Net in its three modes (shapes, padding, sampling, clamps)."""

from __future__ import annotations

import pytest
import torch

from models.unet.prob_unet import ProbUNet, pad_amounts, soft_clamp
from training import REPO_ROOT
from training.config import load_config

CONFIG = REPO_ROOT / "configs" / "dry_run.yaml"
H, W = 200, 300


def small_model(mode: str, **changes: object) -> ProbUNet:
    """A reduced model (same structure as the config, fewer channels) for fast tests."""
    settings = {
        "mode": mode,
        "channels": [8, 8, 8, 8],
        "bottleneck": 8,
        "norm_groups": 4,
        "latent_dim": 3,
        "latent_channels": [4, 4, 4, 4],
        "fcomb_layers": 2,
        "fcomb_width": 8,
        "logvar_clamp": (-14.0, 2.0),
        "log_sigma_clamp": (-6.0, 4.0),
    }
    settings.update(changes)
    return ProbUNet(**settings)


def inputs(batch: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Random input ``[B, 2, H, W]`` and target ``[B, 1, H, W]`` with a fixed seed."""
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(batch, 2, H, W, generator=generator)
    target = torch.rand(batch, 1, H, W, generator=generator)
    return x, target


def test_pad_amounts_for_sicm_size() -> None:
    """200x300 is padded to 208x304 for 4 downsamplings."""
    left, right, top, bottom = pad_amounts(H, W, 16)
    assert (H + top + bottom, W + left + right) == (208, 304)


def test_full_config_model_shapes() -> None:
    """The dry-run config builds a model whose outputs have the input's size."""
    config = load_config(CONFIG)
    model = ProbUNet.from_config(config["model"]).eval()
    x, target = inputs(batch=1)
    with torch.no_grad():
        out = model(x, target)
    assert out["mean"].shape == (1, 1, H, W)
    assert out["logvar"].shape == (1, 1, H, W)
    assert out["post_mu"].shape == (1, config["model"]["latent_dim"])


@pytest.mark.parametrize("mode", ["mean", "gaussian", "prob"])
def test_output_shapes(mode: str) -> None:
    """Mean (and log-variance) are [B, 1, H, W] in every mode."""
    model = small_model(mode)
    x, target = inputs()
    out = model(x, target)
    assert out["mean"].shape == (2, 1, H, W)
    if mode == "mean":
        assert out["logvar"] is None
    else:
        assert out["logvar"].shape == (2, 1, H, W)
    assert ("prior_mu" in out) == (mode == "prob")


def test_prob_latent_source() -> None:
    """With a target z comes from the posterior; without, only the prior is computed."""
    model = small_model("prob")
    x, target = inputs()
    with_target = model(x, target)
    without = model(x)
    assert with_target["post_mu"].shape == (2, 3)
    assert "post_mu" not in without
    assert without["z"].shape == (2, 3)


def test_sample_shapes_and_spread() -> None:
    """``sample`` returns K predictions; different z give different means in prob mode."""
    model = small_model("prob").eval()
    x, _ = inputs()
    means, logvars = model.sample(x, 4, generator=torch.Generator().manual_seed(1))
    assert means.shape == (4, 2, 1, H, W)
    assert logvars.shape == (4, 2, 1, H, W)
    assert not torch.allclose(means[0], means[1])


@pytest.mark.parametrize("mode", ["mean", "gaussian"])
def test_sample_deterministic_modes(mode: str) -> None:
    """Deterministic modes return K = 1."""
    model = small_model(mode).eval()
    x, _ = inputs()
    means, logvars = model.sample(x, 8)
    assert means.shape == (1, 2, 1, H, W)
    assert (logvars is None) == (mode == "mean")


def test_sampling_is_reproducible_with_generator() -> None:
    """The same generator seed gives the same samples."""
    model = small_model("prob").eval()
    x, _ = inputs()
    a, _ = model.sample(x, 2, generator=torch.Generator().manual_seed(5))
    b, _ = model.sample(x, 2, generator=torch.Generator().manual_seed(5))
    assert torch.equal(a, b)


@pytest.mark.parametrize("variance_head", ["detached", "shared"])
def test_logvar_clamped(variance_head: str) -> None:
    """The predicted log-variance stays within the configured range."""
    model = small_model(
        "gaussian", logvar_clamp=(-0.1, 0.1), variance_head=variance_head
    )
    head = model.var_fcomb if variance_head == "detached" else model.fcomb
    with torch.no_grad():
        head.out.bias.fill_(50.0)
    x, _ = inputs()
    logvar = model(x)["logvar"]
    assert logvar.min() >= -0.1
    assert logvar.max() <= 0.1


def test_gradients_reach_all_parameters_in_prob_mode() -> None:
    """A loss on mean, log-variance and the latent parameters trains every parameter."""
    model = small_model("prob")
    x, target = inputs()
    out = model(x, target)
    loss = (
        out["mean"].mean()
        + out["logvar"].mean()
        + out["prior_mu"].sum()
        + out["prior_log_sigma"].sum()
    )
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing


def test_invalid_settings_fail() -> None:
    """Unknown modes and indivisible group numbers raise."""
    with pytest.raises(ValueError, match="mode"):
        small_model("diffusion")
    with pytest.raises(ValueError, match="norm_groups"):
        small_model("mean", channels=[6, 8, 8, 8])


def test_outputs_float32_under_bf16_autocast() -> None:
    """Mean and log-variance stay float32 when the U-Net runs in bf16."""
    model = small_model("prob")
    x, target = inputs()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, target)
    assert out["mean"].dtype == torch.float32
    assert out["logvar"].dtype == torch.float32


@pytest.mark.parametrize("mode", ["gaussian", "prob"])
def test_detached_variance_head_isolates_nll(mode: str) -> None:
    """With the detached head, a loss on the log-variance trains only the variance head."""
    model = small_model(mode, variance_head="detached")
    x, target = inputs()
    model(x, target)["logvar"].mean().backward()
    trained = {n for n, p in model.named_parameters() if p.grad is not None}
    assert trained
    assert all(n.startswith("var_fcomb.") for n in trained)


def test_shared_variance_head_reaches_unet() -> None:
    """With the shared head, a loss on the log-variance also trains the U-Net."""
    model = small_model("gaussian", variance_head="shared")
    x, target = inputs()
    model(x, target)["logvar"].mean().backward()
    assert any(
        p.grad is not None for n, p in model.named_parameters() if n.startswith("unet.")
    )


def test_mean_unchanged_by_variance_head_mode() -> None:
    """Mean mode builds no variance head, whatever ``variance_head`` says."""
    model = small_model("mean", variance_head="detached")
    assert model.var_fcomb is None
    assert model.fcomb.out.out_channels == 1


def test_config_without_variance_head_builds_shared() -> None:
    """Model configs from before ``variance_head`` existed load as the shared head."""
    config = load_config(CONFIG)["model"]
    config = {k: v for k, v in config.items() if k != "variance_head"}
    model = ProbUNet.from_config({**config, "mode": "gaussian"})
    assert model.var_fcomb is None
    assert model.fcomb.out.out_channels == 2


def test_invalid_variance_head_rejected() -> None:
    """An unknown ``variance_head`` raises."""
    with pytest.raises(ValueError, match="variance_head"):
        small_model("gaussian", variance_head="frozen")


def test_clip_gradients_separates_variance_head() -> None:
    """A huge variance-head gradient is clipped without shrinking the rest."""
    from training.train import clip_gradients

    model = small_model("gaussian", variance_head="detached")
    x, target = inputs()
    out = model(x, target)
    (out["mean"].mean() + 1e6 * out["logvar"].mean()).backward()
    before = model.fcomb.out.weight.grad.clone()
    norms = clip_gradients(model, max_norm=1e3)
    assert norms["grad_norm_var"] > 1e3
    assert norms["grad_norm"] < 1e3
    assert torch.equal(model.fcomb.out.weight.grad, before)
    head = torch.cat([p.grad.flatten() for p in model.var_fcomb.parameters()])
    assert head.norm() == pytest.approx(1e3, rel=1e-4)


def test_soft_clamp_bounds_identity_and_gradient() -> None:
    """Soft clamp stays in range, is ~identity inside, and keeps a gradient outside."""
    x = torch.tensor([-100.0, -14.0, -9.0, -4.0, 0.0, 50.0], requires_grad=True)
    y = soft_clamp(x, -14.0, -4.0)
    assert float(y.min()) >= -14.0 - 1e-4  # float rounding of the second softplus
    assert float(y.max()) <= -4.0 + 1e-4
    assert float(y[2]) == pytest.approx(-9.0, abs=0.02)
    y.sum().backward()
    assert bool(
        (x.grad[:-1] > 0).all()
    )  # at 50 the gradient underflows, as softplus does


def test_soft_logvar_clamp_lets_the_head_learn() -> None:
    """A variance head starting above the bound gets a gradient with the soft clamp only."""
    grads = {}
    for clamp_mode in ("hard", "soft"):
        model = small_model(
            "gaussian", logvar_clamp=(-14.0, -4.0), logvar_clamp_mode=clamp_mode
        )
        with torch.no_grad():
            model.var_fcomb.out.bias.fill_(0.0)
        x, _ = inputs(1)
        model(x)["logvar"].sum().backward()
        grads[clamp_mode] = float(model.var_fcomb.out.bias.grad.abs().sum())
    assert grads["hard"] == 0.0
    assert grads["soft"] > 0.0


def test_invalid_clamp_mode_fails() -> None:
    """An unknown clamp mode is rejected."""
    with pytest.raises(ValueError, match="logvar_clamp_mode"):
        small_model("gaussian", logvar_clamp_mode="smooth")
    with pytest.raises(ValueError, match="logvar_clamp_mode"):
        load_config(CONFIG, ["model.logvar_clamp_mode=smooth"])


@pytest.mark.parametrize("variance_head", ["detached", "shared"])
def test_soft_mode_starts_logvar_inside_range(variance_head: str) -> None:
    """With the soft clamp the initial log-variance lies near upper bound - 2."""
    model = small_model(
        "gaussian",
        logvar_clamp=(-14.0, -4.0),
        logvar_clamp_mode="soft",
        variance_head=variance_head,
    )
    x, _ = inputs(1)
    with torch.no_grad():
        logvar = model(x)["logvar"]
    assert abs(float(logvar.mean()) + 6.0) < 1.5
