# VIESI Project Guidelines (v3)

![The VISIT v3 architecture](src/assets/images/System_Architecture.png)
*Figure 1: The VISIT v3 architecture, incorporating SSM/MLA, multi-bit-depth MoD/MoE, a verified inference loop, and post-quantum cryptographic (PQC) signing/authentication.*

---

## 1. Overview

**VIESI** is an experimental next-generation sequence architecture designed to surpass standard Dense Transformers in efficiency, long-context scaling, verifiable multi-step reasoning, quantization robustness, and post-quantum artifact integrity:
- **Hybrid Backbone:** Linear State Space Models (Mamba-2 / SSM style) interleaved with **Sparse Sliding Window Attention** and **Multi-head Latent Attention (MLA)** for $O(N)$ scaling and compact KV cache.
- **Dynamic & Sparse Compute + Adaptive Quantization:** **Mixture of Depths (MoD)** token routing/skipping and **Sparse Mixture of Experts (MoE)** with configurable **BitLinear** layers (`1.58-bit` ternary `{-1, 0, +1}`, `4-bit`, `8-bit`, or high-precision fallback) to balance throughput and quantization robustness.
- **Verifiable & Latency-Optimized Recurrent Depth Loop:** Iterative latent refinement with **Adaptive Early Exit**, **Selective Anchor Token Triggering**, **Shared Loop Weights**, **Latent State Carry-over**, **CUDA Graph / compiled execution**, and **StepVerifierHead** consistency/drift checks.
- **Post-Quantum Cryptography (PQC) Artifact Signing:** Sign and verify benchmark/checkpoint artifacts (`src/security/pqc_artifact.py`) aligned with NIST PQC standards (`ML-DSA` / FIPS 204, `SLH-DSA` / FIPS 205, `ML-KEM` / FIPS 203), with explicit fallback logging when `liboqs` is unavailable.
**Standalone Python library (`src/viesi.py`) & `transformers` integration (`src/export/hf_export.py`):** Allows for direct use via `import viesi` or export to a standard `transformers` directory format (`config.json` + weights).

---

## 2. Repository Structure

```text
viesi/
├── README.md
├── assets/
│   └── viesi_architecture_v3.png
├── configs/
│   ├── balanced.yaml
│   ├── formal_verification.yaml
│   ├── long_context.yaml
│   └── reasoning.yaml
├── src/
│   ├── viesi.py
│   ├── train.py
│   ├── infer.py
│   ├── benchmark.py
│   ├── model/
│   │   ├── __init__.py
│   │   ├── bitlinear.py
│   │   ├── hybrid_block.py
│   │   ├── mod_moe.py
│   │   ├── recurrent_depth.py
│   │   ├── verifier_head.py
│   │   └── viesi_model.py
│   ├── security/
│   │   ├── __init__.py
│   │   └── pqc_artifact.py
│   └── export/
│       ├── __init__.py
│       └── hf_export.py
└── tests/
    ├── test_early_exit_and_moe.py
    ├── test_pqc_artifact.py
    ├── test_shapes_and_grads.py
    └── test_step_consistency.py
```

---

## 3. Configuration profiles (`configs/*.yaml`)

* **`balanced.yaml`:** Default balanced configuration (`weight_bits: 1.58`, `max_loops: 3`, `mod_keep_ratio: 0.75`).
* **`long_context.yaml`:** Prioritize speed and memory for long contexts (`max_loops: 2`, more relaxed early exit threshold, `anchor_trigger_rate_target: 0.15`, `mod_keep_ratio: 0.60`).
* **`reasoning.yaml`:** Increase the maximum number of iterations (`max_loops: 5`), tighter convergence threshold, `weight_bits: 4` and a higher anchor activation rate (`0.70`).
* **`formal_verification.yaml`:** Tighten verification at every step (`max_loops: 6`, `verifier_loss_weight: 0.20`, `weight_bits: 8`, `latent_carry_over: false` to avoid state drift between separate problems).

---

## 4. Quick setup and execution guide

### Step 1: Environment setup
```bash
pip install torch pyyaml pytest transformers
```
*(If exported `model.safetensors`, install more `safetensors`; If using the original PQC on a supported system, install `liboqs` / `liboqs-python` corresponding.)*

### Step 2: Running automated tests
Run from the root directory `viesi/`:
```bash
python -m pytest
```

### Step 3: Use the library directly `viesi` in Python
```python
import sys
sys.path.insert(0, "src")

import torch
import viesi

client = viesi.ViesiClient.from_preset("balanced", configs_dir="configs")
prompt_ids = torch.randint(0, client.model.config.vocab_size, (1, 16))
out = client.generate(prompt_ids, max_new_tokens=8)

print("Shape:", out["token_ids"].shape)
print("Mean loops:", round(out["mean_avg_loops"], 3))
print("Early exit rate:", round(out["mean_early_exit_rate"], 3))
```

### Step 4: Model training, inference, and benchmarking
```bash
python src/train.py --config configs/balanced.yaml --steps 3
python src/infer.py --config configs/balanced.yaml --prompt-len 32 --max-new-tokens 8
python src/benchmark.py --config configs/balanced.yaml --context-lengths 64 256
```
After running `src/benchmark.py`, the system generates `benchmark_results.json` and `benchmark_report.md`.

### Step 5: Export the standard model `transformers`
```bash
python src/export/hf_export.py   --config configs/balanced.yaml   --output-dir export/viesi-hf   --dtype fp32   --sign-pqc
```
The `export/viesi-hf` directory will contain `config.json`, the weights file (`model.safetensors` or `pytorch_model.bin`), `viesi_export_manifest.json`, the accompanying source code, and the `.pqc.json` signature files (when `--sign-pqc` is enabled).

---

## 5. Runtime notes (0.3.1)

Version **0.3.1** keeps the 0.3.0 hybrid (SSM every block, sliding-window MLA every `attention_interval`, MoD+MoE, recurrent depth) and changes how it runs:

- The SSM recurrence is a chunked parallel scan. Set `VIESI_SSM_SEQUENTIAL=1` to use the original token loop. On CUDA, if `mamba-ssm` or `flash-linear-attention` is installed, `VIESI_SSM_BACKEND=auto` uses a fused kernel only after it matches the PyTorch scan.
- `model(..., use_cache=True)` returns a `ViesiCache` (SSM state, windowed MLA latents, MoD and anchor scores). The next call can pass only the new tokens. `ViesiClient.generate` uses that cache, so each new token does not re-run the prefix.
- Cached logits match a full forward when every token is kept by MoD (`mod_keep_ratio=1`) and every token is an anchor (`anchor_trigger_rate_target=1`). Global top-k routing depends on future scores, so a sparse keep-ratio does not replay the past exactly.
- Attention uses `F.scaled_dot_product_attention` on the sliding window, not a dense `T×T` mask.
- Eval-mode BitLinear quantizes weights once and packs ternary values 4-per-byte. Training still uses the straight-through estimator. Triton is optional and not required for CPU.
- `FastSSMBlock` is the optional Mamba-2 block (kernel when `mamba-ssm` and CUDA are present, otherwise a depthwise conv). It is not the backbone scan.

Install and import:

```bash
pip install -e .
```

```python
import torch
import viesi

client = viesi.ViesiClient.from_preset("balanced", configs_dir="configs")
prompt_ids = torch.randint(0, client.model.config.vocab_size, (1, 16))
out = client.generate(prompt_ids, max_new_tokens=8)
```

Do not treat this README as a speed claim. Long-context latency, throughput, and GPU memory versus a same-size Transformer have to be measured on the target GPU (see `src/benchmark.py` and the attached bench script). A CPU micro-benchmark only checks the scan and a small model.

## 6. Fast inference path (0.3.2)

`configs/fast.yaml` and `configs/fast_e1.yaml` turn off Mixture-of-Depths, Mixture-of-Experts, recurrent depth, the verifier, and BitLinear activation quantization. Each SSM layer is a Mamba-2 mixer (expand 2, state 64, head dim 64) plus a dense SwiGLU. `fast_e1` is the ~139M variant intended for a matched Llama comparison.

`model.ssm_backend` reports the kernel actually selected:

- `mamba_ssm` — fused chunk scan (and causal-conv1d when that call succeeds), only if a one-time CUDA probe matches the PyTorch reference
- `fla` — flash-linear-attention, under the same probe, and only for a state size of 1
- `pytorch` — the reference SSD scan, which is what CPU and a missing or mismatched kernel use

Attention on CUDA tries FlashAttention's `window_size`, then FlexAttention's block mask, then blocked SDPA. The mask for the blocked path is per query block, not a full `L×L` matrix. With `static_kv_cache: true`, keys live in a fixed window ring.

```python
out = model.prefill(prompt_ids, num_logits_to_keep=1)  # chunked; logits are (B, 1, V)
step = model.decode_one_token(next_id, out.cache)
```

`ViesiClient.generate(..., compile_decode=True)` compiles `decode_one_token` with `torch.compile(..., mode="reduce-overhead")`. Leave it off unless you are on a GPU and want a CUDA graph.

Install the optional kernels with `pip install viesi[fast]` (Linux, CUDA). The default install stays PyTorch-only so CPU tests run without those packages.

`benchmarks/fair_bench.py` is the measurement script (bf16, last-token logits, compiled and eager decode, VIESI chunked prefill vs a parameter-matched Llama). It does not bake in a speedup. The published 0.3.1 RTX 4090 run was slower than Llama; 0.3.2 has to be timed on a GPU before anyone treats it as faster.

Older profiles (`balanced`, `long_context`, `reasoning`, `formal_verification`) still build the diagonal SSM, MoD/MoE, and recurrent depth from 0.3.1.

## 7. Working guidelines for programming agents (Codex, Grokbot, ...)

1. **Pre-fix check:** Review the directory structure, YAML configuration, and relevant tests before modifying the source code.
2. **Maintain shape & contract:** All model blocks must preserve the dimensions `[batch, seq_len, hidden_dim]` for hidden tensors and return all required telemetry/loss fields.
3. **No hidden fallbacks:** When an external library (such as `safetensors` or `liboqs`) is missing, use an explicit fallback mechanism accompanied by a clear notification or label.
4. **Verification before completion:** Run `python -m pytest` and test `train.py`, `infer.py`, `benchmark.py`, or `hf_export.py` after the update.
