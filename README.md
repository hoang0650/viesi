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
├── benchmarks/
│   └── fair_bench.py
├── configs/
│   ├── balanced.yaml
│   ├── fast.yaml
│   ├── fast_e1.yaml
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
│   │   ├── mamba2_block.py
│   │   ├── mod_moe.py
│   │   ├── recurrent_depth.py
│   │   ├── ssm_kernel.py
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
* **`fast.yaml` / `fast_e1.yaml` (0.3.3):** Inference profiles. Mixture-of-Depths, Mixture-of-Experts, recurrent depth, the verifier, and BitLinear activation quantization are off. SSM layers are Mamba-2 (expand 2, state 64, head dim 64) plus a dense SwiGLU. `fast_e1` is the ~139M (138,852,768 parameter) variant used for a matched Llama comparison. `static_kv_cache` is on and `prefill_chunk_size` is 4096.

---

## 4. Quick setup and execution guide

### Step 1: Environment setup

Package version **0.3.3**:

```bash
pip install viesi==0.3.3
```

The base install is PyTorch and PyYAML only, so CPU tests do not need CUDA kernels. On Linux with CUDA, the optional extra pulls in `mamba-ssm`, `causal-conv1d`, `flash-linear-attention`, and `flash-attn`:

```bash
pip install 'viesi[fast]==0.3.3'
```

For a checkout of this repo, `pip install -e .` or `pip install -e '.[fast]'` instead of the pinned release. `transformers` and `safetensors` are only needed for Hugging Face export (`pip install 'viesi[hf]'`). PQC signing falls back when `liboqs` is not installed.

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

## 5. Fast inference path (0.3.3)

`configs/fast.yaml` and `configs/fast_e1.yaml` are the inference profiles. Older profiles (`balanced`, `long_context`, `reasoning`, `formal_verification`) still build the diagonal SSM, MoD/MoE, and recurrent depth.

`model.ssm_backend` is the kernel that passed a one-time CUDA check against the PyTorch reference:

- `mamba_ssm` — `mamba_chunk_scan_combined` for prefill, and `selective_state_update` plus `causal_conv1d_update` for a single token
- `fla` — flash-linear-attention, only if that same check passes (state size 1)
- `pytorch` — what CPU and a missing or mismatched kernel use

0.3.3 fixes three 0.3.2 failures in `src/model/mamba2_block.py`:

- The reference scan now uses `dA = exp(dt * A)` and an input term `dt * x * B`, including the same dt softplus/bias clamp and `D` skip as `mamba_chunk_scan_combined`. 0.3.2 omitted `dt` on the input, so the self-check rejected `mamba_ssm` (max error 3.72; with `dt` included the same comparison is 0.0085) and every token fell through a Python loop.
- Chunked prefill keeps a multi-token conv when a conv state already exists (`causal_conv1d_fn` with `initial_states`, or a manual concat of that state). It no longer calls the single-token `causal_conv1d_update` for a chunk longer than one token. SSM state is passed with `initial_states` / `return_final_states`.
- Decode is one recurrence step, not a chunk-scan of length 1. Without the kernel, prefill is a vectorized chunked SSD scan, not a Python loop over the sequence.

```python
import torch
import viesi

client = viesi.ViesiClient.from_preset("fast_e1", configs_dir="configs")
model = client.model
print(viesi.__version__, model.ssm_backend)

prompt_ids = torch.randint(0, model.config.vocab_size, (1, 8192), device=client.device)
prefill = model.prefill(prompt_ids, chunk_size=4096, num_logits_to_keep=1)
print(tuple(prefill.logits.shape))  # (1, 1, vocab)

out = client.generate(prompt_ids, max_new_tokens=32, compile_decode=True)
```

`compile_decode=True` wraps `decode_one_token` in `torch.compile(..., mode="reduce-overhead")` (a CUDA graph on a GPU build of PyTorch). Leave it off for CPU or for the first debug run. `num_logits_to_keep=1` is the generate default so the LM head does not materialize every position.

Attention on CUDA still tries FlashAttention `window_size`, then FlexAttention, then blocked SDPA. `static_kv_cache` keeps a fixed window ring.

`benchmarks/fair_bench.py` compares `fast_e1` with a parameter-matched HF Llama (bf16, last-token logits, StaticCache, compiled and eager decode). It writes only the numbers from the machine that ran it.

### Measured 0.3.2 GPU results

On the 0.3.2 GPU benchmark, VIESI was slower than the matched Llama. With `mamba_ssm` forced, prefill was about **0.62×** Llama. Decode at batch 1 was **22.7 tok/s** versus Llama **172.7 tok/s**. Decode at 4K context used about **21–29% less** memory than Llama. Those figures are for 0.3.2, whose self-check was still rejecting the fused scan until `dt` was added to the reference.

**0.3.3 benchmark numbers are pending.** Do not treat this release as faster than Llama until `benchmarks/fair_bench.py` has been run on a GPU with `viesi[fast]` installed.

## 7. Working guidelines for programming agents (Codex, Grokbot, ...)

1. **Pre-fix check:** Review the directory structure, YAML configuration, and relevant tests before modifying the source code.
2. **Maintain shape & contract:** All model blocks must preserve the dimensions `[batch, seq_len, hidden_dim]` for hidden tensors and return all required telemetry/loss fields.
3. **No hidden fallbacks:** When an external library (such as `safetensors` or `liboqs`) is missing, use an explicit fallback mechanism accompanied by a clear notification or label.
4. **Verification before completion:** Run `python -m pytest` and test `train.py`, `infer.py`, `benchmark.py`, or `hf_export.py` after the update.
