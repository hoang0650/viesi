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
├── docs/
│   └── benchmarks/
│       ├── v033_speed_memory.png
│       └── v034_speed_memory.png
├── configs/
│   ├── balanced.yaml
│   ├── fast.yaml
│   ├── fast_e1.yaml
│   ├── fast_e2.yaml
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
* **`fast.yaml` / `fast_e1.yaml`:** Inference profiles. Mixture-of-Depths, Mixture-of-Experts, recurrent depth, the verifier, and BitLinear activation quantization are off. SSM layers are Mamba-2 (expand 2, state 64, head dim 64) plus a dense SwiGLU. `fast_e1` is the 138,852,768-parameter variant used for the 0.3.3 Llama comparison. `static_kv_cache` is on and `prefill_chunk_size` is 4096.
* **`fast_e2.yaml`:** Same layout as `fast_e1` with SSM state 32 instead of 64 (plus the 0.3.5 `dt_bias` parameters). It is not benchmarked. A smaller state is not known to be faster than 64 on an RTX 4090; measure it before preferring it.
* **`reasoning_verified.yaml`:** Turns on optional verifiable depth. The new heads are untrained and are not a verifier until you train them.

---

## 4. Quick setup and execution guide

### Step 1: Environment setup

Package version **0.3.5**:

```bash
pip install viesi==0.3.5
```

The base install is PyTorch and PyYAML only, so CPU tests do not need CUDA kernels. On Linux with CUDA, the optional extra pulls in `mamba-ssm`, `causal-conv1d`, `flash-linear-attention`, and `flash-attn`:

```bash
pip install 'viesi[fast]==0.3.5'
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

## 5. Fast inference path (0.3.4)

`configs/fast.yaml` and `configs/fast_e1.yaml` are the inference profiles. Older profiles (`balanced`, `long_context`, `reasoning`, `formal_verification`) still build the diagonal SSM, MoD/MoE, and recurrent depth.

`model.ssm_backend` is the kernel that passed a one-time CUDA check against the PyTorch reference:

- `mamba_ssm` — `mamba_chunk_scan_combined` for prefill, and `selective_state_update` for a single token when that call matches the Mamba-2 step layout. A failure is warned once. `VIESI_SSM_STRICT=1` raises instead of using the PyTorch step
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

`compile_decode=True` wraps `decode_one_token` in `torch.compile(..., mode="reduce-overhead")` after marking the preallocated cache buffers static. `num_logits_to_keep=1` is the generate default so the LM head does not materialize every position. Whether that capture is faster than eager has not been measured for 0.3.4. On 0.3.3 the same flag was slower than eager and errored at long context.

Attention on CUDA still tries FlashAttention `window_size`, then FlexAttention, then blocked SDPA. `static_kv_cache` keeps a fixed window ring.

`benchmarks/fair_bench.py` is the measurement script. The headline numbers below are the RTX 4090 run of VIESI 0.3.4 (`fast_e1` and `fast_e2`). The 0.3.3 tables are kept underneath. **0.3.5 is released and its benchmark is pending; a slowdown is under investigation. There are no 0.3.5 speed numbers here.**

### Long-context memory (`fast_e1`)

`fast_e1` keeps memory flat in sequence length aside from the input ids:

- 2 of 16 layers are sliding-window attention (every 8th layer). The KV cache is a static ring of 512 latent vectors (`latent_dim` 128), plus one scratch buffer of that same shape. It does not grow with the prompt.
- The other 14 layers are Mamba-2. The conv state is width 3 and the SSM state is `(batch, heads, 64, 64)`. Neither depends on length.
- `prefill` uses chunks of 4096. A prompt no longer than one chunk is a single forward. Only the last chunk builds logits, and only `num_logits_to_keep` positions (1 in `generate`).
- Mixture-of-Depths, Mixture-of-Experts, and recurrent depth are off, so there is no score history or carry that grows with the prompt.

A 256K, 512K, or 1M prompt uses that same cache. The input ids and the current chunk are the parts that grow with length. A CPU test checks the bound on a tiny model. The 0.3.4 RTX 4090 run measured those lengths; see the benchmark section.

The design target was parity or better at 512–8K and at least 10× at 256K–1M for both prefill and decode. The 0.3.4 measurement is in the next section: prefill is still slower through 8K, and the 10× prefill ratio starts at 512K. Decode does not hit 10×. 0.3.5 has no measurement yet.

## 5b. Decode fixes and optional verification (0.3.5)

`dt_bias` is a learned per-head vector. Decode passes it to `selective_state_update` expanded to `(nheads, headdim)` with `dt_softplus=True`, so the kernel applies the bias and softplus itself. A missing `dt_bias` in an old checkpoint is filled from the module default. The CUDA step is also registered as `viesi::ssm_step` so a compiler can treat the state update as one mutating op.

The attention ring used by `fast_e1` always attends its fixed window. A `cache_pos` tensor of shape `(1,)` and a `valid_pos` buffer (initialised to -1) replace the Python length in the one-token path. Prompts no longer than `prefill_chunk_size` (4096 on `fast_e1`) are still one forward, and that first chunk still tries FlashAttention. Query and latent projections are one matrix. `generate` and `prefill` still default to one logit position.

`mamba_split_conv1d_scan_combined` is not used. It convolves `x`, `B`, and `C` as one sequence; this block convolves `x` only, and switching would change the layer.

Verifiable depth is off unless `recurrent_depth.enable_verifiable_depth` is true (`configs/reasoning_verified.yaml`). It adds a shared refinement cell, a halting head trained with a PonderNet geometric prior (`ponder_lambda` default 0.5), and eight learned statement slots. The trace keeps per-step halt, progress, and alignment scores plus the slot summary, not every latent. **Untrained heads are not evidence of verification.**

`viesi.reasoning.riemann_priors` holds optional priors inspired by the spacing of zeta zeros: the first 1024 ordinates, a GUE log-gas penalty on singular values, RoPE frequencies rescaled from those ordinates, an init for `A_log` / `dt_bias`, and a contraction penalty `||h_k - h_{k-1}||` against `2^{-(k+1)}`. Each flag defaults off. None of this is a proof of the Riemann hypothesis, and none of it has a measured effect until a model is trained with the flag on. `benchmarks/ablation_035.py` only describes variants V0–V3.

`fast_e2` still uses SSM state 32. That choice may not be faster than state 64 on an RTX 4090.

0.3.6 stops the fused RMSNorm path from calling Triton with `eps=None` (that fallback was recompiling on every call in the 0.3.5 run). The GPU speed after the fix has not been measured. Zeta RoPE, when the flag is on, is applied in prefill and in decode. The GUE penalty, when its flag is on, is added in training on the MLA latent rows even if verifiable depth is off. The contraction penalty still runs only inside verifiable depth. `reasoning_verified.yaml` sets `verifier_loss_weight` to 0.10 so a weight of 0 does not drop those losses. All of those flags still default off.

## 6. Benchmarks (0.3.4, RTX 4090)

VIESI 0.3.4 `fast_e1` and `fast_e2` versus a same-size Llama and a GPT-2-style Transformer, one RTX 4090, bf16, random weights, last-token logits, 512 through 1M tokens. Speed ratio is the faster Transformer's p50 divided by VIESI's p50. VIESI prefill is the median of three processes. Transformers are one process. **0.3.5 has no benchmark in this section.**

![Prefill speed ratio, prefill memory, and decode throughput for VIESI 0.3.4 versus Llama and a GPT-2-style Transformer, with 0.3.3 marked for reference](docs/benchmarks/v034_speed_memory.png)

### Verdict

Shipped `fast_e1` prefill is slower than the faster Transformer at 512 (2.91×), 2K (2.07×), and 8K (1.61×), and slower than 0.3.3 at those lengths (39.1 / 27.7 / 56.7 ms versus 19.2 / 18.8 / 43.5 ms). It is faster from 32K (1.29×), 2.01× at 64K, 3.06× at 128K, and 6.40× at 256K. It reaches at least 10× only from 512K (12.57×) and is 25.45× at 1M, where GPT-2 OOMs. `fast_e2` is the same shape: 2.04× / 2.00× / 1.52× slower through 8K, then 1.32×, 2.09×, 3.49×, 6.36×, 12.44×, and 25.12×.

Prefill peak for `fast_e1` stays between 291 MB and 380 MB. At 1M that is 380 MB versus Llama 18,979 MB (0.02×). `fast_e2` is 286–374 MB.

Shipped decode (the faster of eager and `reduce-overhead` compile, median of three processes at 4K–128K) is 3.82× slower than the best Transformer at 4K batch 1 (68.5 tok/s versus 261.7). It is still slower at 4K batch 8 (4.50×) and at 32K batch 1 (1.60×). It is faster at 32K batch 8 (1.53×) and at 128K batch 1 (1.18×). From 128K batch 8 through 1M batch 8, only VIESI runs.

The "patched" columns are one process of `fast_e1` with a `dt_bias` change so `selective_state_update` runs. They are not the shipped median. At 4K batch 1 that run is 37.1 tok/s eager and 0.1 tok/s compiled (7.05× slower than the Transformer, against 3.82× for the shipped median). At 4K batch 8 it is 4.64× slower (shipped 4.50×). At 32K batch 1 it is 1.93× slower (shipped 1.60×). At 32K batch 8 it is 1.33× faster (shipped 1.53×). At 128K batch 1 it is 56.1 / 53.3 tok/s (1.26×). `fast_e2` patched, and patched decode past 128K, were not measured.

### Prefill (batch 1), p50 ms

| Context | Llama | GPT-2 | fast_e1 | fast_e2 | e1 vs best | e2 vs best | 0.3.3 ms | 0.3.3 vs Llama |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 13.5 | 13.4 | 39.1 | 27.5 | 2.91× slower | 2.04× slower | 19.2 | 2.00× slower |
| 2K | 13.4 | 17.7 | 27.7 | 26.8 | 2.07× slower | 2.00× slower | 18.8 | 1.96× slower |
| 8K | 35.3 | 40.9 | 56.7 | 53.6 | 1.61× slower | 1.52× slower | 43.5 | 1.24× slower |
| 32K | 293.5 | 296.6 | 228.1 | 221.6 | 1.29× faster | 1.32× faster | 195.8 | 1.49× faster |
| 64K | 905.5 | 906.4 | 450.2 | 433.2 | 2.01× faster | 2.09× faster | 394.4 | 2.28× faster |
| 128K | 3,080.7 | 3,076.7 | 1,004.1 | 881.8 | 3.06× faster | 3.49× faster | 787.4 | 3.89× faster |
| 256K | 11,299.3 | 11,287.6 | 1,764.1 | 1,774.2 | 6.40× faster | 6.36× faster | | |
| 512K | 44,039.2 | 44,090.0 | 3,503.1 | 3,539.6 | 12.57× faster | 12.44× faster | | |
| 1M | 177,993.7 | OOM | 6,994.9 | 7,087.0 | 25.45× faster | 25.12× faster | | |

### Prefill peak memory (MB)

GPT-2 includes a learned position table of 1,048,832 × 768 in bf16 (1.5 GB).

| Context | Llama | GPT-2 | fast_e1 | fast_e2 | fast_e1 / Llama |
|---:|---:|---:|---:|---:|---:|
| 512 | 285 | 1,849 | 291 | 286 | 1.02× |
| 2K | 311 | 1,898 | 325 | 320 | 1.04× |
| 8K | 421 | 2,096 | 373 | 366 | 0.89× |
| 32K | 859 | 2,889 | 373 | 366 | 0.43× |
| 64K | 1,444 | 3,945 | 373 | 367 | 0.26× |
| 128K | 2,613 | 6,058 | 373 | 367 | 0.14× |
| 256K | 4,951 | 10,285 | 374 | 368 | 0.08× |
| 512K | 9,627 | 18,736 | 376 | 370 | 0.04× |
| 1M | 18,979 | OOM | 380 | 374 | 0.02× |

### Decode (tok/s, sum over the batch)

Shipped rates are medians of 3 processes at 4K–128K and 1 process at 512K and 1M. "Best Transformer" is the fastest of Llama StaticCache compiled, Llama DynamicCache eager, GPT-2 static compiled, and GPT-2 HF eager.

| Context | Batch | Best Transformer | e1 eager | e1 compiled | e2 eager | e2 compiled | e1 MB | Best shipped / best Transformer |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4K | 1 | 261.7 (GPT-2 static compiled, 2,338 MB) | 48.9 | 68.5 | 52.5 | 64.4 | 372 | 3.82× slower |
| 4K | 8 | 1950.6 (GPT-2 static compiled, 4,400 MB) | 273.4 | 433.5 | 296.3 | 431.5 | 1,063 | 4.50× slower |
| 32K | 1 | 107.5 (GPT-2 HF eager, 4,905 MB) | 39.4 | 58.5 | 46.2 | 67.3 | 425 | 1.60× slower |
| 32K | 8 | 323.3 (GPT-2 static compiled, 18,388 MB) | 302.1 | 485.2 | 398.8 | 496.2 | 1,124 | 1.53× faster |
| 128K | 1 | 44.4 (GPT-2 HF eager, 16,426 MB) | 51.7 | 36.5 | 52.6 | 37.1 | 479 | 1.18× faster |
| 128K | 8 | all OOM | 395.0 | 284.2 | 409.6 | 294.2 | 1,177 | only VIESI |
| 512K | 1 | all OOM | 37.7 | 28.5 | 53.1 | 37.9 | 481 | only VIESI |
| 512K | 8 | all OOM | 295.2 | 285.9 | 408.7 | 291.4 | 1,201 | only VIESI |
| 1M | 1 | all OOM | 52.1 | 37.7 | 53.7 | 37.5 | 485 | only VIESI |
| 1M | 8 | all OOM | 408.7 | 284.2 | 293.6 | 217.9 | 1,232 | only VIESI |

Supplementary one-process `fast_e1` patched `dt_bias` run (eager / compiled). `fast_e2` patched was not measured. Past 128K the patched run was not measured.

| Context | Batch | Patched eager | Patched compiled | Best patched / best Transformer |
|---:|---:|---:|---:|---:|
| 4K | 1 | 37.1 | 0.1 | 7.05× slower |
| 4K | 8 | 315.2 | 420.2 | 4.64× slower |
| 32K | 1 | 55.8 | 53.9 | 1.93× slower |
| 32K | 8 | 428.9 | 417.6 | 1.33× faster |
| 128K | 1 | 56.1 | 53.3 | 1.26× faster |
| 128K | 8 | 440.4 | 421.7 | only VIESI |

### Cost per 1M tokens ($0.89/h)

Decode rows are the best shipped VIESI rate. The patched decode costs from the same table are in parentheses and are not the shipped figure.

| Workload | Cheapest Transformer | fast_e1 | fast_e2 | Best VIESI / cheapest Transformer |
|---|---:|---:|---:|---:|
| Prefill 512 | $0.0065 | $0.0189 | $0.0133 | 2.04× |
| Prefill 2K | $0.0016 | $0.0033 | $0.0032 | 2.00× |
| Prefill 8K | $0.0011 | $0.0017 | $0.0016 | 1.52× |
| Prefill 32K | $0.0022 | $0.0017 | $0.0017 | 0.76× |
| Prefill 64K | $0.0034 | $0.0017 | $0.0016 | 0.48× |
| Prefill 128K | $0.0058 | $0.0019 | $0.0017 | 0.29× |
| Prefill 256K | $0.0106 | $0.0017 | $0.0017 | 0.16× |
| Prefill 512K | $0.0208 | $0.0017 | $0.0017 | 0.08× |
| Prefill 1M | $0.0420 | $0.0016 | $0.0017 | 0.04× |
| Decode 4K batch 1 (patched $6.660) | $0.945 | $3.610 | | 3.82× |
| Decode 4K batch 8 (patched $0.588) | $0.127 | $0.570 | | 4.50× |
| Decode 32K batch 1 (patched $4.431) | $2.299 | $3.675 | | 1.60× |
| Decode 32K batch 8 (patched $0.576) | $0.765 | $0.498 | | 0.65× |
| Decode 128K batch 1 (patched $4.408) | $5.566 | $4.701 | | 0.84× |
| Decode 128K batch 8 (patched $0.561) | OOM | $0.604 | | only VIESI |
| Decode 512K batch 1 | OOM | $4.657 | | only VIESI |
| Decode 512K batch 8 | OOM | $0.605 | | only VIESI |
| Decode 1M batch 1 | OOM | $4.605 | | only VIESI |
| Decode 1M batch 8 | OOM | $0.605 | | only VIESI |

### Methodology and caveats

- Speed and memory only. Weights are random. There is no quality comparison.
- VIESI prefill is the median of the p50s of 3 processes. Transformers are 1 process (20 runs at or below 8K, 10 at 32K, 5 from 64K through 512K or fewer when a call exceeds 60 s, 1 at 1M). Shipped decode is the median of 3 processes at 4K–128K and 1 process at 512K and 1M.
- This pod is slower than the 0.3.3 pod at short context. Llama prefill at 512 is 13.5 ms here and 9.6 ms on the 0.3.3 pod; at 2K it is 13.4 ms versus 9.6 ms. From 8K to 128K the two Llama runs are 35.3 vs 35.0, 293.5 vs 292.3, 905.5 vs 900.9, and 3,080.7 vs 3,063.1 ms.
- GPT-2 includes the 1,048,832 × 768 position table (1.5 GB of the GPT-2 memory figures).
- The patched `dt_bias` decode is one process, not the three-process shipped median.
- 0.3.5 is the current release. Its benchmark has not been run. A slowdown is under investigation. Do not read any 0.3.5 speed into this section.

<details>
<summary>0.3.3 benchmark (earlier RTX 4090 pod)</summary>

VIESI 0.3.3 (`fast_e1`, 138,852,768 parameters) versus a same-size Llama (137,847,552 parameters) and a GPT-2-style Transformer (137,983,488 parameters, plus a learned position table). bf16, random weights, last-token logits. Prefill is the median of three processes. Decode throughput is the sum over the batch.

![Prefill speed ratio, prefill peak memory, and decode throughput for VIESI 0.3.3 versus Llama and a GPT-2-style Transformer](docs/benchmarks/v033_speed_memory.png)

### Verdict

1. **Faster than a same-size Transformer: partially met.** Prefill is faster only from 32K (1.49× at 32K, 2.28× at 64K, 3.89× versus Llama and 3.92× versus GPT-2 at 128K). It is about 2× slower at 512 and 2K (2.00× / 1.96× versus Llama, 2.16× / 2.17× versus GPT-2) and 1.09–1.24× slower at 8K. Decode is slower at 4K (0.25× eager, 0.31× for the best VIESI variant) and at 32K batch 1 (0.53× / 0.66×). It is faster at 32K batch 8 (1.60× / 1.91×) and at 128K batch 1 (1.50× / 1.96×). At 128K batch 8 only VIESI runs.
2. **Less memory: met from 8K.** Prefill peak stays at 377–378 MB from 8K through 128K. That is −56% / −74% / −86% versus Llama and −76% / −85% / −92% versus GPT-2 at 32K / 64K / 128K. At 512 and 2K it is about the same as Llama (+2–4%). Decode at 128K batch 1 is 378 MB versus 8,757 MB (Llama) and 15,850 MB (GPT-2 HF eager).
3. **Cost: met only at long context.** On the same $0.89/h GPU, VIESI prefill per 1M prompt tokens is 2.16× / 2.17× / 1.24× the cheapest Transformer at 512 / 2K / 8K, then 0.67× / 0.44× / 0.26× at 32K / 64K / 128K ($0.0015 versus $0.0058 at 128K). Decode per 1M generated tokens is about 3.2× at 4K and 1.51× at 32K batch 1, then 0.52× at 32K batch 8 and 0.51× at 128K batch 1. At 128K batch 8 only VIESI runs ($0.401).
4. **Scaling: met.** Prefill time grows about linearly (~166–168K tok/s from 32K to 128K) at constant memory. The Transformers fall from ~112K tok/s at 32K to ~43K tok/s at 128K. Decode stays flat from 4K to 128K (66.6–67.9 tok/s eager at batch 1, 526.8–537.8 tok/s at batch 8). Llama's compiled static cache drops from 247.7 tok/s at 4K batch 1 to 10.7 tok/s at 128K batch 1, and every Transformer OOMs at 128K batch 8.

### Prefill (batch 1)

p50 milliseconds and peak MB. The last two columns are the 0.3.2 reference (as shipped, and with `mamba_ssm` forced). 0.3.2 was not run past 8K as shipped, and the forced path crashed from 8K.

| Context | Llama ms | GPT-2 ms | VIESI ms | Llama MB | GPT-2 MB | VIESI MB | vs Llama | vs GPT-2 | 0.3.2 shipped ms | 0.3.2 forced ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 9.6 | 8.9 | 19.2 | 285 | 505 | 291 | 2.00× slower | 2.16× slower | 6828.9 | 189.2 |
| 2K | 9.6 | 8.6 | 18.8 | 311 | 554 | 325 | 1.96× slower | 2.17× slower | 26776.5 | 189.2 |
| 8K | 35.0 | 40.1 | 43.5 | 421 | 752 | 377 | 1.24× slower | 1.09× slower | 105340.1 | crash |
| 32K | 292.3 | 292.4 | 195.8 | 859 | 1545 | 377 | 1.49× faster | 1.49× faster | skipped | crash |
| 64K | 900.9 | 899.8 | 394.4 | 1444 | 2601 | 378 | 2.28× faster | 2.28× faster | skipped | crash |
| 128K | 3063.1 | 3082.9 | 787.4 | 2613 | 4714 | 378 | 3.89× faster | 3.92× faster | skipped | crash |

0.3.2 decode, for reference: compiled decode at 4K was 22.7 tok/s at batch 1 and 182.8 tok/s at batch 8, and used 21% / 29% less memory than Llama. 0.3.3 eager decode at 4K is 67.9 / 528.8 tok/s, with peak memory 372 MB versus Llama 576 MB (−35%) at batch 1 and 1,056 MB versus 2,457 MB (−57%) at batch 8.

### Decode

tok/s after warmup. "Best Transformer" is the fastest measured variant. VIESI "compile, no graphs" is one supplementary `torch.compile` pass without CUDA graphs. The bench032 `reduce-overhead` compile is listed because it is the path `compile_decode=True` uses; it is not the best VIESI number.

| Context | Batch | Best Transformer | VIESI eager | VIESI compile, no graphs | VIESI `reduce-overhead` | VIESI MB | Eager / best | Best VIESI / best |
|---:|---:|---|---:|---:|---|---:|---:|---:|
| 4K | 1 | 270.9 (GPT-2 static compiled, 822 MB) | 67.9 | 83.8 | 12.8 | 372 | 0.25× | 0.31× |
| 4K | 8 | 2050.6 (GPT-2 static compiled, 3354 MB) | 528.8 | 628.7 | 81.0 | 1056 | 0.26× | 0.31× |
| 32K | 1 | 126.5 (GPT-2 HF eager, 4329 MB) | 66.6 | 83.7 | 11.9 | 377 | 0.53× | 0.66× |
| 32K | 8 | 329.5 (GPT-2 static compiled, 17342 MB) | 526.8 | 630.4 | error | 1102 | 1.60× | 1.91× |
| 128K | 1 | 44.4 (GPT-2 HF eager, 15850 MB) | 66.8 | 87.1 | error | 378 | 1.50× | 1.96× |
| 128K | 8 | all Transformers OOM | 537.8 | 617.1 | error | 1109 | only VIESI | only VIESI |

Llama at those points, for context: static compiled 247.7 / 1914.0 (4K), 41.6 / 321.4 (32K), 10.7 / OOM (128K); DynamicCache eager 79.7 / 618.2, 79.2 / 177.0, 43.1 / OOM. The 128K batch-1 Llama DynamicCache peak is 8,757 MB.

### Memory at 128K

| | Llama | GPT-2 | VIESI 0.3.3 |
|---|---:|---:|---:|
| Prefill peak | 2,613 MB | 4,714 MB | 378 MB |
| Decode batch 1 | 8,757 MB | 15,850 MB | 378 MB |
| Decode batch 8 | OOM | OOM | 1,109 MB |

### Cost per 1M tokens ($0.89/h)

| Workload | Llama | GPT-2 | VIESI 0.3.3 | VIESI / cheapest Transformer |
|---|---:|---:|---:|---:|
| Prefill 512 | $0.0046 | $0.0043 | $0.0093 | 2.16× |
| Prefill 2K | $0.0012 | $0.0010 | $0.0023 | 2.17× |
| Prefill 8K | $0.0011 | $0.0012 | $0.0013 | 1.24× |
| Prefill 32K | $0.0022 | $0.0022 | $0.0015 | 0.67× |
| Prefill 64K | $0.0034 | $0.0034 | $0.0015 | 0.44× |
| Prefill 128K | $0.0058 | $0.0058 | $0.0015 | 0.26× |
| Decode 4K batch 1 | $0.998 | $0.913 | $2.949 | 3.23× |
| Decode 4K batch 8 | $0.129 | $0.121 | $0.393 | 3.26× |
| Decode 32K batch 1 | $3.121 | $1.954 | $2.955 | 1.51× |
| Decode 32K batch 8 | $0.769 | $0.750 | $0.392 | 0.52× |
| Decode 128K batch 1 | $5.731 | $5.562 | $2.838 | 0.51× |
| Decode 128K batch 8 | OOM | OOM | $0.401 | — |

### Methodology and caveats

- Speed and memory only. Weights are random. There is no quality comparison.
- Prefill is the median of the p50s of 3 processes. The spread of those three p50s is at most 3.2%, except Llama at 512 (7.9%).
- The Llama decode baseline is the faster of compiled StaticCache and HF DynamicCache. At 32K and 128K batch 1, DynamicCache eager is faster than the compiled static cache (79.2 vs 41.6 tok/s at 32K; 43.1 vs 10.7 at 128K).
- GPT-2 is an HF `GPT2LMHeadModel` (sdpa) with an enlarged position table, 131,328 × 768 (100,859,904 parameters, about 192 MB of the GPT-2 memory figures). It was built at 1,024 positions and then the table was swapped in, because the stock mask buffer is about 17 GB per layer at 128K.
- GPT-2 ran on a second pod. Llama prefill on that pod matches the first pod within 1% from 8K to 128K, and is about 40% slower at 512 and 2K, so the GPT-2 short-context numbers are, if anything, pessimistic. The VIESI re-run on that second pod is not used here.

</details>

## 7. 0.3.3 issues addressed in 0.3.4

The 0.3.3 RTX 4090 run left five bugs. 0.3.4 changes the code as follows. The 0.3.4 speed tables are in the benchmark section. The only direct check of the `dt_bias` step kernel is the one-process "patched" column there.

1. **Single-step kernel layout.** `selective_state_update` is called the way `Mamba2.step` calls it: `x` is `(B, nheads, headdim)`, `dt` is expanded to `(B, nheads, headdim)`, `A` to `(nheads, headdim, d_state)`, `B` and `C` to `(B, ngroups, d_state)`, and `D` to `(nheads, headdim)`. A failure warns once. `VIESI_SSM_STRICT=1` raises. A CUDA test checks that the kernel path is taken when `mamba_ssm` is installed.
2. **Compiled decode.** Conv state, SSM state, and the attention ring (including its scratch buffer) are allocated once and updated in place. `generate(..., compile_decode=True)` marks those buffers static before `torch.compile(..., mode="reduce-overhead")`. A CUDA test checks that compiled and eager decode logits match.
3. **One conv per layer.** The fused causal conv is used when it succeeds. The PyTorch conv runs only as the fallback.
4. **Flash attention with a KV prefix.** A chunk whose queries are the suffix of the keys uses `flash_attn_func` with a causal window, including chunks after the first. SDPA remains the fallback.
5. **Test isolation.** An autouse fixture resets the process-global SSM backend cache, and the CPU backend test forces `VIESI_SSM_BACKEND=pytorch`.

`configs/fast_e2.yaml` lowers the SSM state from 64 to 32 (138,164,640 parameters) and leaves the attention pattern, window, and chunk size alone. It is an unbenchmarked option. `fast_e1` is unchanged and is the config behind the 0.3.3 tables.

## 8. Working guidelines for programming agents (Codex, Grokbot, ...)

1. **Pre-fix check:** Review the directory structure, YAML configuration, and relevant tests before modifying the source code.
2. **Maintain shape & contract:** All model blocks must preserve the dimensions `[batch, seq_len, hidden_dim]` for hidden tensors and return all required telemetry/loss fields.
3. **No hidden fallbacks:** When an external library (such as `safetensors` or `liboqs`) is missing, use an explicit fallback mechanism accompanied by a clear notification or label.
4. **Verification before completion:** Run `python -m pytest` and test `train.py`, `infer.py`, `benchmark.py`, or `hf_export.py` after the update.
