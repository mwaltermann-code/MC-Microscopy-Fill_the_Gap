"""Focused correctness tests for the mask-conditioned microscopy EDM."""

import torch

from models.diffusion.model import EDMConfig, MicroscopyEDM, model_from_config


def tiny_model(attention: bool = True) -> MicroscopyEDM:
    return MicroscopyEDM(
        EDMConfig(
            widths=(8, 16, 24, 32),
            dropout=0.0,
            attention=attention,
            sigma_data=0.35,
        )
    )


def test_training_loss_is_finite_and_differentiable():
    torch.manual_seed(3)
    model = tiny_model()
    target = torch.rand(2, 1, 16, 20)
    missing = torch.zeros_like(target)
    missing[:, :, 4:12, 5:15] = 1.0
    damaged = target * (1.0 - missing)

    loss = model.training_loss(target, damaged, missing)
    loss.backward()

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert model.network.output.weight.grad is not None
    assert torch.isfinite(model.network.output.weight.grad).all()


def test_sampling_shape_data_consistency_and_seed_reproducibility():
    torch.manual_seed(4)
    model = tiny_model(attention=False).eval()
    damaged = torch.rand(1, 1, 16, 20)
    missing = torch.zeros_like(damaged)
    missing[:, :, 3:13, 6:14] = 1.0
    damaged = damaged * (1.0 - missing)

    first = model.sample(damaged, missing, steps=3, seeds=(11, 12), sigma_max=1.0)
    repeat = model.sample(damaged, missing, steps=3, seeds=(11, 12), sigma_max=1.0)

    assert first.shape == (2, 1, 1, 16, 20)
    assert torch.equal(first, repeat)
    observed = (1.0 - missing).bool().expand_as(first)
    expected = damaged.unsqueeze(0).expand_as(first)
    assert torch.equal(first[observed], expected[observed])
    assert not torch.equal(first[0][missing.bool()], first[1][missing.bool()])


def test_denoise_and_checkpoint_config_keep_original_shape():
    model = tiny_model(attention=False)
    restored = model_from_config(model.config_dict)
    noisy = torch.randn(2, 1, 16, 20)
    damaged = torch.randn_like(noisy)
    missing = torch.ones_like(noisy)
    result = restored.denoise(noisy, torch.tensor([0.1, 0.2]), damaged, missing)
    assert result.shape == noisy.shape
    assert restored.config_dict == model.config_dict


def test_karras_schedule_is_decreasing_and_ends_at_zero():
    schedule = MicroscopyEDM.karras_schedule(8, 0.002, 5.0, 7.0, torch.device("cpu"))
    assert schedule.shape == (9,)
    assert schedule[-1] == 0
    assert torch.all(schedule[:-2] > schedule[1:-1])


def test_empty_mask_is_rejected():
    model = tiny_model(attention=False)
    image = torch.rand(1, 1, 16, 20)
    try:
        model.training_loss(image, image, torch.zeros_like(image))
    except ValueError as error:
        assert "missing pixel" in str(error)
    else:
        raise AssertionError("an empty missing mask must be rejected")
