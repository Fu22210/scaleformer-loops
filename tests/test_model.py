"""Small CPU-only mechanism tests. The analysis-only environment skips this file."""

import numpy as np
import pytest

from loops.metrics import interpolate

torch = pytest.importorskip("torch")
pytest.importorskip("performer_pytorch")
pytest.importorskip("reformer_pytorch")

from choose_depth import run_prefix  # noqa: E402
from exit_probe import Model, configuration  # noqa: E402
from models.InformerMS import resize  # noqa: E402


@pytest.fixture
def inputs():
    torch.set_num_threads(1)
    torch.manual_seed(101)
    history = torch.randn(5, 32, 7)
    draft = torch.cat([history[:, -16:], torch.zeros(5, 24, 7)], dim=1)
    return history, torch.randn(5, 32, 4), draft, torch.randn(5, 40, 4)


def make(variant, monkeypatch):
    cfg = configuration(24)
    cfg.d_model, cfg.n_heads, cfg.d_ff = 32, 4, 64
    monkeypatch.setenv("SF_VARIANT", variant)
    torch.manual_seed(23)
    return Model(cfg).eval()


@torch.no_grad()
def forward(model, inputs, **kwargs):
    torch.manual_seed(101)
    return model(*inputs, **kwargs)


def test_separate_copies_begin_equal_but_do_not_share_storage(monkeypatch, inputs):
    shared = make("official", monkeypatch)
    separate = make("untied", monkeypatch)
    blocks = [separate, *separate.replicas]
    assert len({next(b.encoder.parameters()).data_ptr() for b in blocks}) == 4
    assert sum(p.numel() for p in separate.parameters()) == 4 * sum(
        p.numel() for p in shared.parameters()
    )
    outputs = forward(shared, inputs)
    assert [t.shape[1] for t in outputs] == [3, 6, 12, 24]
    for a, b in zip(outputs, forward(separate, inputs)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("variant", ["official", "reset", "untied", "untied_reset"])
def test_draft_perturbation_propagates_only_with_feedback(variant, monkeypatch, inputs):
    model = make(variant, monkeypatch)
    baseline = forward(model, inputs)
    handle = None

    def perturb_once(module, args, forecast):
        handle.remove()
        return forecast + 10

    handle = model.decoder.register_forward_hook(perturb_once)
    changed = forward(model, inputs)
    assert not torch.equal(changed[0], baseline[0])
    assert torch.equal(changed[-1], baseline[-1]) == ("reset" in variant)


def test_previous_forecast_is_detached(monkeypatch, inputs):
    model = make("official", monkeypatch)
    previous = torch.randn(5, 5, 7, requires_grad=True)
    draft = model.make_draft(inputs[2], previous, 16, 4)
    assert not draft.requires_grad
    torch.testing.assert_close(draft[:, :4], inputs[2][:, :16].reshape(5, 4, 4, 7).mean(2))


@torch.no_grad()
def test_gate_really_skips_work_and_preserves_predictions(monkeypatch, inputs):
    model = make("official", monkeypatch)
    predictions = forward(model, inputs)
    coarse = resize(predictions[2])
    np.testing.assert_allclose(coarse.numpy(), interpolate(predictions[2].numpy(), 24), atol=1e-6)
    _, _, score = forward(model, inputs, exit_threshold=-1)
    for cutoff in (-1, float(score.median()), 1e6):
        seen = []
        hook = model.encoder.register_forward_pre_hook(
            lambda module, args: seen.append(len(args[0]))
        )
        answer, refine, _ = forward(model, inputs, exit_threshold=cutoff)
        hook.remove()
        assert seen == [5, 5, 5] + ([int(refine.sum())] if refine.any() else [])
        torch.testing.assert_close(
            answer,
            torch.where(refine[:, None, None], predictions[-1], coarse),
            rtol=2e-5,
            atol=3e-5,
        )
    torch.manual_seed(101)
    torch.testing.assert_close(run_prefix(model, inputs, 3), coarse)
    assert model.scales == [8, 4, 2, 1]
    with pytest.raises(ValueError, match="eval mode"):
        model.train()(*inputs, exit_threshold=0)


def test_objective_supervises_every_resolution():
    from exp.exp_main import training_loss

    target = torch.zeros(2, 24, 7)
    scales = [8, 4, 2, 1]
    predictions = [torch.ones(2, 24 // scale, 7, requires_grad=True) for scale in scales]
    loss, logged = training_loss(predictions, target, scales)
    assert logged == 1.0
    assert loss.item() == pytest.approx((1 + 1 / 2 + 1 / 4 + 1 / 8) / 2)
    loss.backward()
    for forecast, scale in zip(predictions, scales):
        assert forecast.grad.sum().item() == pytest.approx(1 / scale)

    single, logged = training_loss(predictions[-1:], target, scales)
    assert single.item() == logged == 1.0
