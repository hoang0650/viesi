from __future__ import annotations

import torch
from src.model.bitlinear import BitLinear
from src.model.hybrid_block import HybridBlock, HybridBlockConfig
from src.model.viesi_model import ViesiConfig, ViesiModel


def test_bitlinear_shapes_and_gradients() -> None:
    layer = BitLinear(32, 64, bias=True)
    x = torch.randn(2, 8, 32, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 8, 64)
    loss = y.sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_hybrid_block_ssm_and_mla() -> None:
    cfg = HybridBlockConfig(hidden_dim=64, sliding_window=8, latent_dim=16, num_heads=4, use_bitlinear=True)
    ssm_block = HybridBlock(cfg, use_attention=False)
    attn_block = HybridBlock(cfg, use_attention=True)
    x = torch.randn(2, 12, 64, requires_grad=True)

    y = attn_block(ssm_block(x))
    assert y.shape == (2, 12, 64)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_viesi_full_forward_and_backward() -> None:
    cfg = ViesiConfig(
        vocab_size=128,
        hidden_dim=64,
        num_layers=4,
        attention_interval=2,
        sliding_window=8,
        latent_dim=16,
        num_heads=4,
        use_bitlinear=True,
    )
    cfg.mod_moe.hidden_dim = 64
    cfg.mod_moe.num_experts = 4
    cfg.recurrent_depth.hidden_dim = 64
    cfg.recurrent_depth.max_loops = 2

    model = ViesiModel(cfg)
    input_ids = torch.randint(0, 128, (2, 10))
    labels = torch.randint(0, 128, (2, 10))

    out = model(input_ids=input_ids, labels=labels)
    assert out.logits.shape == (2, 10, 128)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert has_grad
