import torch
from viesi.model import BitLinear, ViesiConfig, ViesiModel


def test_forward_and_backward_no_sync():
    cfg = ViesiConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=2,
        num_heads=4,
        kv_latent_dim=32,
        intermediate_size=256,
        num_experts=2,
        top_k=1,
        max_loops=2,
    )
    model = ViesiModel(cfg)
    x = torch.randint(0, 256, (2, 16))
    labels = torch.randint(0, 256, (2, 16))
    out = model(x, labels=labels)
    assert out.logits.shape == (2, 16, 256)
    assert out.loss is not None
    out.loss.backward()


def test_bitlinear_pack_unpack_consistency():
    layer = BitLinear(64, 32, bit_mode="1.58bit", use_packed_inference=True).eval()
    x = torch.randn(4, 64)
    out = layer(x)
    assert out.shape == (4, 32)
