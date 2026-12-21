"""Reference recurrence, causality, cache parity and mixed-precision safeguards."""

import pytest
import torch

from scripts.llama3_to_viesi.common import make_config
from scripts.llama3_to_viesi.distill import StageModel, optimizer_groups
from scripts.qwen3_to_viesi.distill_e2e import e2e_optimizer_groups
from viesi import ViesiModel, ensure_long_horizon_ssm_heads_
from viesi.model.mamba2_block import Mamba2Block, bias_half_lives
from viesi.model.spectral_ssm import complex_ssd, damping, rotary_frequencies


def test_complex_ssd_matches_independent_complex128_token_recurrence():
    torch.manual_seed(166)
    x = torch.randn(2, 71, 3, 4)
    dt, b, c = torch.randn(2, 71, 3), torch.randn(2, 71, 8), torch.randn(2, 71, 8)
    a, skip, bias = torch.randn(3, 3)
    start = torch.randn(2, 3, 4, 8)
    omega = rotary_frequencies("zeta", 8)
    y, end = complex_ssd(x, dt, a, b, c, skip, bias, omega, start)
    h = torch.view_as_complex(start.double().unflatten(-1, (-1, 2)))
    reference = []
    for t in range(x.shape[1]):
        step = torch.nn.functional.softplus(dt[:, t].double() + bias)
        rate = -(0.25 + 0.5 * a.double().sigmoid())[:, None] + 1j * omega.double()
        transition = torch.exp(step[..., None] * rate)
        drive = torch.view_as_complex(b[:, t].double().unflatten(-1, (-1, 2)))
        h = transition[:, :, None] * h + (
            step[:, :, None, None] * x[:, t, :, :, None] * drive[:, None, None]
        )
        read = torch.view_as_real(h).flatten(-2) * c[:, t, None, None, :]
        reference.append(read.sum(-1) + x[:, t].double() * skip[:, None])
    torch.testing.assert_close(y, torch.stack(reference, dim=1).float(), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(end, torch.view_as_real(h).flatten(-2).float(), rtol=2e-5, atol=2e-5)
    carry = start.clone()
    with torch.inference_mode():
        for t in range(x.shape[1]):
            i = slice(t, t + 1)
            step_y, carry = complex_ssd(x[:, i], dt[:, i], a, b[:, i], c[:, i], skip, bias, omega, carry)
            torch.testing.assert_close(step_y[:, 0], reference[t].float(), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(carry, end, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("kind", ["zeta", "standard"])
def test_causality_and_cache_across_conv_and_ssd_boundaries(kind):
    torch.manual_seed(29)
    block = Mamba2Block(16, d_state=8, headdim=4, expand=1).eval()
    block.enable_complex_state(kind)
    x = torch.randn(2, 85, 16)
    with torch.inference_mode():
        full, end = block(x, use_cache=True)
        altered = x.clone()
        altered[:, 63:] *= -4
        torch.testing.assert_close(block(altered)[:, :63], full[:, :63], rtol=0, atol=0)
        cache, pos, pieces = None, 0, []
        for n in (1, 2, 60, 1, 1, 19, 1):
            part, new = block(x[:, pos:pos + n], state=cache, use_cache=True)
            if n == 1 and cache is not None:
                assert new is cache
            pieces.append(part)
            pos, cache = pos + n, new
        torch.testing.assert_close(torch.cat(pieces, 1), full)
        torch.testing.assert_close(cache, end)
        assert cache[1].shape == (2, 4, 4, 8) and cache[1].dtype == torch.float32


def test_protected_parameters_survive_bf16_and_both_optimizers():
    torch.manual_seed(234)
    config = make_config(64, 16, 2, 32, 4, 8, 2, (1,))
    config.complex_ssm = "zeta"
    student = StageModel(ViesiModel(config))
    block = student.core.layers[0]["hybrid"].core
    protected = [block.A_log, block.D, block.dt_bias, block.conv_bias, block.norm.weight]
    for groups in (optimizer_groups(student), e2e_optimizer_groups(student, 1e-4)):
        decay = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
        assert all(decay[id(p)] == 0 for p in protected)
        assert decay[id(block.in_proj.weight)] > 0
    original = [p.detach().clone() for p in protected]
    student.to(torch.bfloat16)
    for value, param in zip(original, protected):
        torch.testing.assert_close(value, param, atol=0, rtol=0)
    assert block.in_proj.weight.dtype == torch.bfloat16
    y, cache = block(torch.randn(2, 17, 16, dtype=torch.bfloat16), use_cache=True)
    assert y.dtype == torch.bfloat16 and cache[1].dtype == torch.float32
    y.float().square().mean().backward()
    for param in protected + [block.in_proj.weight]:
        assert torch.isfinite(param.grad).all() and torch.count_nonzero(param.grad)


@pytest.mark.parametrize("assign", [True, False])
def test_meta_reload_real_weights_without_new_state_or_cache_keys(assign):
    torch.manual_seed(5)
    config = make_config(64, 16, 2, 32, 4, 8, 2, (1,))
    base = ViesiModel(config).state_dict()
    config.complex_ssm = "zeta"
    model = ViesiModel(config).eval()
    model.load_state_dict(base, strict=True)
    with torch.device("meta"):
        restored = ViesiModel(config).eval()
    assert list(base) == list(restored.state_dict())
    if not assign:
        restored.to_empty(device="cpu")
    restored.load_state_dict(base, strict=True, assign=assign)
    ids = torch.randint(64, (2, 14))
    torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)


def test_damping_and_long_horizon_seeding_use_the_actual_rotary_rate():
    torch.testing.assert_close(damping(torch.tensor([-100., 0., 100.])), torch.tensor([.25, .5, .75]))
    block = Mamba2Block(32, d_state=8, headdim=4, expand=1)
    block.enable_complex_state("standard")
    rates, biases = block.A_log.clone(), block.dt_bias.clone()
    ensure_long_horizon_ssm_heads_(block)
    assert torch.equal(rates, block.A_log)
    half = bias_half_lives(block.A_log, block.dt_bias, complex_state=True)
    seeded = half[block.dt_bias != biases].sort().values
    torch.testing.assert_close(seeded, torch.tensor([1e5, 1e6]), rtol=2e-6, atol=0)
    with pytest.raises(ValueError, match="even"):
        Mamba2Block(16, d_state=3).enable_complex_state("zeta")
    with pytest.raises(ValueError, match="frequencies"):
        block.enable_complex_state("unknown")
