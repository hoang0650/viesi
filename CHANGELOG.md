# Changelog

## 0.3.1

- Chunked parallel SSM scan in pure PyTorch (`parallel_ssm_scan`). It implements the same diagonal recurrence as the 0.3.0 token loop. `VIESI_SSM_SEQUENTIAL=1` keeps that loop. On CUDA, `VIESI_SSM_BACKEND=auto` tries mamba-ssm's selective scan and flash-linear-attention and keeps them only when a one-time check matches the PyTorch scan.
- `FastSSMBlock` remains the optional Mamba-2 module (CUDA kernel when `mamba-ssm` is installed, depthwise conv otherwise). The backbone itself stays on VIESI's scan so numeric tests do not depend on that package.
- Incremental `ViesiCache`: SSM state, sliding-window MLA latents, and MoD/anchor scores. `generate` and `forward(..., use_cache=True)` decode one token at a time. Last-position logits match a full forward when MoD keeps every token and every anchor is active (global top-k routing is not prefix-stable).
- Recurrent depth no longer syncs `exited.all()` back to the host. Exited tokens stay masked on device.
- MoE dispatch is grouped: one expert-count read, then only routed tokens enter each expert. MoD still drops the low-score tokens before that dispatch.
- Sliding-window attention uses `scaled_dot_product_attention` on a window slice, not a dense `T×T` mask.
- BitLinear eval mode caches packed ternary weights (4 values per byte) and reuses the unpacked matrix. Training still uses the straight-through quantizer, including activation quantization. Triton is not required; CPU falls back to PyTorch.
- `ViesiConfig` accepts both the 0.3.0 fields (`hidden_dim`, `num_layers`, …) and the alias names used by the 0.3.1 tests (`hidden_size`, `num_hidden_layers`, `bit_mode`, …).
- Package layout: `import viesi` and `from viesi.model import ...`. Version 0.3.1.

GPU speed and memory versus a same-size Transformer are not claimed here. Measure them on the target GPU; the CPU micro-benchmark only checks the scan and a small model.
