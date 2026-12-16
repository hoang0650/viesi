"""CPU checks for the dense Mamba-2 / windowed MLA / global MLA path."""
from __future__ import annotations

import pytest
import torch

from viesi.model import global_mla, mamba2_block
from viesi.model.hybrid_block import MultiHeadLatentAttention
from viesi.model.long_rope import LongRoPE
from viesi.model.viesi_model import ViesiConfig, ViesiModel


def _hybrid(rope):
    torch.manual_seed(391)
    return ViesiModel(ViesiConfig(
        vocab_size=48, hidden_dim=32, num_layers=4, num_heads=4, latent_dim=8,
        attention_interval=2, global_mla_layer_indices=(3,), sliding_window=7,
        attention_qk_norm=True, static_kv_cache=True, long_context_rope=rope,
        ssm_impl="mamba2", ssm_headdim=8, ssm_d_state=4, ssm_expand=1,
        tie_embeddings=False, use_bitlinear=False, use_recurrent_depth=False,
        use_mod=False, use_moe=False,
    )).eval()


@pytest.mark.parametrize("rope", [False, True])
@torch.inference_mode()
def test_hybrid_causal_prefill_resume_and_decode(monkeypatch, rope):
    monkeypatch.setattr(global_mla.GlobalLatentCache, "page_size", 7)
    monkeypatch.setattr(global_mla, "_FLASH_TILE", 13)
    model = _hybrid(rope)
    ids = torch.randint(48, (2, 70))
    full = model(ids).logits
    # A future change must not affect any earlier row, even across SSD block 64.
    altered = ids.clone()
    altered[:, 64:] = (altered[:, 64:] + 1) % 48
    torch.testing.assert_close(model(altered).logits[:, :64], full[:, :64])

    # Resume a partially filled ring, then cross many ring and latent page wraps.
    first = model.prefill(ids[:, :3], chunk_size=2)
    resumed = model.prefill(ids[:, 3:65], cache=first.cache, chunk_size=11)
    torch.testing.assert_close(resumed.logits, full[:, 64:65], atol=2e-5, rtol=2e-5)
    for i in range(65, 70):
        result = model.decode_one_token(ids[:, i:i + 1], resumed.cache)
        torch.testing.assert_close(result.logits, full[:, i:i + 1], atol=2e-5, rtol=2e-5)
        assert result.cache.hybrid[1].cache_pos.tolist() == [i + 1]
        assert result.cache.hybrid[3].length == i + 1


@torch.inference_mode()
def test_prefill_logit_suffix_across_partial_last_chunk():
    model = _hybrid(True)
    ids = torch.randint(48, (1, 17))
    full = model(ids).logits
    for keep in (0, 1, 7, 17, 20):
        out = model.prefill(ids, chunk_size=5, num_logits_to_keep=keep)
        expected = full[:, -keep:] if keep else full[:, :0]
        torch.testing.assert_close(out.logits, expected, atol=2e-5, rtol=2e-5)


@torch.inference_mode()
def test_dynamic_window_cache_releases_prompt_storage():
    torch.manual_seed(392)
    layer = MultiHeadLatentAttention(32, 4, 8, sliding_window=5).eval()
    layer.rotary = LongRoPE(1e6)
    x = torch.randn(2, 75, 32)
    expected = layer(x)
    cache = None
    for start, end in ((0, 33), (33, 74), (74, 75)):
        out, cache = layer(x[:, start:end], kv_cache=cache, use_cache=True)
        torch.testing.assert_close(out, expected[:, start:end], atol=2e-5, rtol=2e-5)
        assert cache.shape == (2, 5, 8)
        if end - start > 1:
            assert cache.untyped_storage().nbytes() == cache.nbytes


@pytest.mark.parametrize("length", [3, 513])
def test_swa_mask_with_invalid_prefix_and_nonzero_offsets(length):
    layer = MultiHeadLatentAttention(8, 1, 4, sliding_window=5)
    # Uniform logits expose mask errors directly as a change of mean position.
    q = torch.zeros(1, 1, length, 8)
    k = torch.zeros(1, 1, length + 4, 8)
    values = torch.arange(4092, 4096 + length, dtype=torch.float32)
    valid = values >= 4094
    v = values[None, None, :, None].expand_as(k)
    actual = layer._attend(q, k, v, q_pos0=4096, k_pos0=4092, key_valid=valid)
    right = values[4:]
    expected = (right + (right - 4).clamp_min(4094)) / 2
    torch.testing.assert_close(actual[0, 0, :, 0], expected, rtol=0, atol=.001)


@pytest.mark.parametrize("boundary", [4096, 32768, 1048576])
def test_rope_uses_absolute_offsets_and_qwen_half_pairs(boundary):
    rope = LongRoPE(25e6, 32)
    x = torch.zeros(1, 1, 3, 8)
    x[..., 0] = 1
    rotated = rope(x, torch.tensor([boundary - 1]))
    phase = torch.arange(boundary - 1, boundary + 2, dtype=torch.float32)
    expected = torch.zeros_like(x)
    gain = 1 + .1 * torch.tensor(32.).log()
    expected[..., 0] = gain * phase.cos()
    expected[..., 4] = gain * phase.sin()
    torch.testing.assert_close(rotated, expected)
    torch.testing.assert_close(rotated[:, :, 1:2], rope(x[:, :, 1:2], boundary))


def test_single_token_bf16_reference_preserves_slow_decay(monkeypatch):
    monkeypatch.setenv("VIESI_SSM_BACKEND", "pytorch")
    # At dt=.001 each decay is closer to 1 than the next smaller BF16 value.
    # Rounding the persistent state to BF16 would keep the impulse forever.
    x = torch.zeros(1, 129, 1, 1, dtype=torch.bfloat16)
    x[:, 0] = 1000.
    dt = torch.full(x.shape[:3], .001)
    a = d = torch.zeros(1)
    b = c = torch.ones_like(dt)
    _, expected = mamba2_block.pytorch_ssd(x, dt, a, b, c, d)
    state = None
    for i in range(x.shape[1]):
        seg = slice(i, i + 1)
        _, state = mamba2_block.ssd_scan(x[:, seg], dt[:, seg], a, b[:, seg], c[:, seg], d, state)
    torch.testing.assert_close(state.float(), expected, rtol=1e-5, atol=1e-6)


def test_width_one_causal_conv_has_no_history():
    x = torch.arange(14.).reshape(1, 7, 2)
    weight, bias = torch.ones(2, 1, 1), torch.zeros(2)
    left, state = mamba2_block._causal_conv(x[:, :3], weight, bias, None, 1)
    assert state.shape == (1, 2, 0)
    right, _ = mamba2_block._causal_conv(x[:, 3:], weight, bias, state, 1)
    torch.testing.assert_close(torch.cat((left, right), dim=1), x)


def test_backend_probe_preserves_training_rng():
    before = torch.random.get_rng_state()
    assert mamba2_block._check_ssm_kernels("auto", "cpu") == "pytorch"
    assert torch.equal(torch.random.get_rng_state(), before)
