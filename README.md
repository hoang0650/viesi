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
│       ├── v036_speed_memory.png
│       └── v036_rh_ablation.png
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
* **`fast.yaml` / `fast_e1.yaml`:** Inference profiles. Mixture-of-Depths, Mixture-of-Experts, recurrent depth, the verifier, and BitLinear activation quantization are off. SSM layers are Mamba-2 (expand 2, state 64, head dim 64) plus a dense SwiGLU. `fast_e1` is the ~139M-parameter profile in the 0.3.6 benchmark (the weight count before the per-head `dt_bias` is 138,852,768). `static_kv_cache` is on and `prefill_chunk_size` is 4096.
* **`fast_e2.yaml`:** Same layout as `fast_e1` with SSM state 32 instead of 64 (plus the `dt_bias` parameters). Both profiles are in the 0.3.6 benchmark. On that run `fast_e2` stays close to `fast_e1` and is not uniformly faster.
* **`reasoning_verified.yaml`:** Turns on optional verifiable depth. The new heads are untrained and are not a verifier until you train them.

---

## 4. Quick setup and execution guide

### Step 1: Environment setup

Package version **0.3.7**:

```bash
pip install viesi==0.3.7
```

The base install is PyTorch and PyYAML only, so CPU tests do not need CUDA kernels. On Linux with CUDA, the optional extra pulls in `mamba-ssm`, `causal-conv1d`, `flash-linear-attention`, and `flash-attn`:

```bash
pip install 'viesi[fast]==0.3.7'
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

## 5. Benchmarks (0.3.6, RTX 4090)

VIESI 0.3.6 `fast_e1` and `fast_e2` versus a same-size Llama and a GPT-2-style Transformer. One pod (`3lt2de3805awpi`, RTX 4090 24 GB, RunPod SECURE, $0.89/h), started 2026-12-15 11:49:37 +0700. Every model ran on that pod, one process at a time. bf16, `inference_mode`, random weights, last-token logits, 512 through 1M tokens. The package was PyPI `viesi==0.3.6`, the same tree as commit `49892f6` (PR #9) aside from assets.

Speed ratio is the faster Transformer's p50 divided by VIESI's p50 (greater than 1 means VIESI is faster). VIESI's p50 is the median of three processes. Transformers are one process.

![Prefill speed ratio, prefill peak memory, and decode throughput for VIESI 0.3.6 versus Llama and a GPT-2-style Transformer](docs/benchmarks/v036_speed_memory.png)

### Verdict

Prefill is slower than the faster Transformer at short context: 3.05× at 512, 2.71× at 2K, and 1.08× at 8K for `fast_e1` (3.10× / 2.74× / 1.10× for `fast_e2`). It is faster from 32K: 1.87× at 32K, 2.96× at 64K, 5.03× at 128K (about 5×), and 9.40× at 256K (9.4×). At least 10× starts only at 512K (18.26×, 18.3× in the run summary) and at 1M (35.59×, 35.6× in the run summary). GPT-2 runs out of memory at 1M prefill. `fast_e2` at those long lengths is 1.86×, 2.87×, 4.96×, 8.97×, 17.65×, and 35.82×.

Prefill peak for `fast_e1` is 291 MB at 512 and 326 MB at 2K, then stays flat from 8K through 1M at 374–381 MB. At 1M that is 381 MB versus Llama 18,979 MB (49.8×). `fast_e2` is 286 MB at 512 and 366–374 MB from 8K through 1M.

Decode, best of eager and compiled, is slower at 4K batch 1 (76.8 vs 263.3 tok/s, 3.43×), 4K batch 8 (602.7 vs 1,990.0, 3.30×), and 32K batch 1 (76.9 vs 166.1, 2.16×). It is faster from 32K batch 8 (600.4 vs 316.8, 1.90×) and 128K batch 1 (77.5 vs 44.3, 1.75×, the `fast_e2` eager rate). From 128K batch 8 through 1M batch 8 only VIESI runs. Across those cells batch 1 is 72.3–78.1 tok/s and batch 8 is 562.3–607.1 tok/s. Decode does not reach 10×. Compiled decode at 4K batch 1 is 0.5 tok/s and is not the rate in that comparison; see Known issues.

### Prefill (batch 1), p50 ms

| Context | Llama | GPT-2 | fast_e1 | fast_e2 | e1 vs best | e2 vs best |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 9.7 | 6.4 | 19.5 | 19.8 | 3.05× slower | 3.10× slower |
| 2K | 10.3 | 7.2 | 19.5 | 19.7 | 2.71× slower | 2.74× slower |
| 8K | 36.2 | 41.4 | 39.2 | 39.9 | 1.08× slower | 1.10× slower |
| 32K | 300.9 | 303.6 | 161.2 | 162.1 | 1.87× faster | 1.86× faster |
| 64K | 931.8 | 933.7 | 315.1 | 324.5 | 2.96× faster | 2.87× faster |
| 128K | 3,174.8 | 3,179.3 | 631.4 | 639.6 | 5.03× faster | 4.96× faster |
| 256K | 11,682.6 | 11,676.4 | 1,242.8 | 1,301.0 | 9.40× faster | 8.97× faster |
| 512K | 45,413.2 | 45,445.4 | 2,487.6 | 2,572.6 | 18.26× faster | 17.65× faster |
| 1M | 184,064.6 | OOM | 5,172.3 | 5,138.0 | 35.59× faster | 35.82× faster |

### Prefill peak memory (MB)

GPT-2 includes its learned position table sized for 1M positions (1,048,832 × 768 in bf16, 1.5 GB). The last column is Llama divided by `fast_e1`.

| Context | Llama | GPT-2 | fast_e1 | fast_e2 | Llama / fast_e1 |
|---:|---:|---:|---:|---:|---:|
| 512 | 285 | 1,849 | 291 | 286 | 1.0× |
| 2K | 311 | 1,898 | 326 | 320 | 1.0× |
| 8K | 421 | 2,096 | 374 | 366 | 1.1× |
| 32K | 859 | 2,889 | 374 | 366 | 2.3× |
| 64K | 1,444 | 3,945 | 374 | 366 | 3.9× |
| 128K | 2,613 | 6,058 | 375 | 367 | 7.0× |
| 256K | 4,951 | 10,285 | 376 | 368 | 13.2× |
| 512K | 9,627 | 18,736 | 379 | 370 | 25.4× |
| 1M | 18,979 | OOM | 381 | 374 | 49.8× |

### Decode (tok/s, sum over the batch)

64 timed steps after 8 warm-up steps. VIESI rates are the median of the processes. "Best Transformer" is the fastest of Llama StaticCache compiled, Llama DynamicCache eager, GPT-2 static compiled, and GPT-2 HF eager. The last column uses the best of `fast_e1` and `fast_e2`, eager or compiled. Compiled 4K batch 1 is the broken point (0.5 tok/s); the 3.43× figure uses eager.

| Context | Batch | Best Transformer | e1 eager | e1 compiled | e2 eager | e2 compiled | e1 MB | Best VIESI / best Transformer |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4K | 1 | 263.3 (GPT-2 static compiled, 2,338 MB) | 76.8 | 0.5 | 72.4 | 0.5 | 373 | 3.43× slower |
| 4K | 8 | 1,990.0 (GPT-2 static compiled, 4,400 MB) | 602.7 | 585.3 | 575.6 | 575.6 | 1,064 | 3.30× slower |
| 32K | 1 | 166.1 (GPT-2 HF eager, 4,905 MB) | 76.9 | 74.2 | 75.7 | 73.8 | 380 | 2.16× slower |
| 32K | 8 | 316.8 (GPT-2 static compiled, 18,388 MB) | 600.4 | 564.5 | 592.5 | 585.8 | 1,070 | 1.90× faster |
| 128K | 1 | 44.3 (GPT-2 HF eager, 16,426 MB) | 77.0 | 74.3 | 77.5 | 73.5 | 381 | 1.75× faster |
| 128K | 8 | all OOM | 603.9 | 578.0 | 584.3 | 577.4 | 1,076 | only VIESI |
| 512K | 1 | all OOM | 75.9 | 72.3 | 77.1 | 74.5 | 384 | only VIESI |
| 512K | 8 | all OOM | 583.1 | 570.2 | 607.1 | 574.3 | 1,100 | only VIESI |
| 1M | 1 | all OOM | 75.8 | 73.9 | 78.1 | 74.1 | 387 | only VIESI |
| 1M | 8 | all OOM | 594.3 | 569.9 | 597.6 | 562.3 | 1,132 | only VIESI |

Transformer variants at the same points, tok/s. 4K batch 1: Llama static compiled 257.0, Llama dynamic eager 104.9, GPT-2 static compiled 263.3, GPT-2 HF eager 169.1. 4K batch 8: 1,894.2 / 791.8 / 1,990.0 / 1,000.7. 32K batch 1: 40.5 / 110.4 / 40.5 / 166.1. 32K batch 8: 313.9 / 176.2 / 316.8 / OOM. 128K batch 1: 10.4 / 43.0 / 10.4 / 44.3. 128K batch 8 and both 512K batches: all four OOM. 1M was not rerun after the 512K out-of-memory.

### Cost per 1M tokens ($0.89/h)

Decode rows use the best of eager and compiled for each VIESI profile. A ratio above 1 means VIESI costs more than the cheapest Transformer on this GPU.

| Workload | Cheapest Transformer | fast_e1 | fast_e2 | Best VIESI / cheapest Transformer |
|---|---:|---:|---:|---:|
| Prefill 512 | $0.0031 | $0.0094 | $0.0096 | 3.05× |
| Prefill 2K | $0.0009 | $0.0024 | $0.0024 | 2.71× |
| Prefill 8K | $0.0011 | $0.0012 | $0.0012 | 1.08× |
| Prefill 32K | $0.0023 | $0.0012 | $0.0012 | 0.54× |
| Prefill 64K | $0.0035 | $0.0012 | $0.0012 | 0.34× |
| Prefill 128K | $0.0060 | $0.0012 | $0.0012 | 0.20× |
| Prefill 256K | $0.0110 | $0.0012 | $0.0012 | 0.11× |
| Prefill 512K | $0.0214 | $0.0012 | $0.0012 | 0.05× |
| Prefill 1M | $0.0434 | $0.0012 | $0.0012 | 0.03× |
| Decode 4K batch 1 | $0.939 | $3.218 | $3.414 | 3.43× |
| Decode 4K batch 8 | $0.124 | $0.410 | $0.429 | 3.30× |
| Decode 32K batch 1 | $1.488 | $3.217 | $3.265 | 2.16× |
| Decode 32K batch 8 | $0.780 | $0.412 | $0.417 | 0.53× |
| Decode 128K batch 1 | $5.584 | $3.211 | $3.190 | 0.57× |
| Decode 128K batch 8 | OOM | $0.409 | $0.423 | only VIESI |
| Decode 512K batch 1 | OOM | $3.256 | $3.208 | only VIESI |
| Decode 512K batch 8 | OOM | $0.424 | $0.407 | only VIESI |
| Decode 1M batch 1 | OOM | $3.261 | $3.167 | only VIESI |
| Decode 1M batch 8 | OOM | $0.416 | $0.414 | only VIESI |

### Methodology and caveats

- Speed and memory only. Weights are random. There is no quality comparison.
- Llama, GPT-2, and both VIESI profiles ran on the same host, one process at a time.
- VIESI prefill and the reported VIESI decode rates are the median of three processes. Transformers are one process.
- The pod was still up for a separate training job when the run notes were written (13:31 +0700). These tables are the inference measurements only. The rental total is not stated because the pod had not been stopped.
- GPT-2's memory includes the 1M-position table (1.5 GB).
- Compiled 4K batch 1 is not a fair compiled-decode number. Later compiled points in the table were taken after that recompile limit was already used up, so they do not show that those shapes are free of the same guard.

### Known issues in the 0.3.6 run

These three showed up while measuring 0.3.6. 0.3.7 changes the code for each of them. None of that has been re-timed on a GPU, so the tables above stay the 0.3.6 numbers, including the 0.5 tok/s compiled cell.

1. **Compiled decode recompiles at 4K batch 1.** `FUSED_NORM_HITS += 1` ran inside the compiled decode graph. Dynamo guarded on that global, so each step recompiled. On this run that point is 0.2–0.5 tok/s (0.5 in the table) until the recompile limit is exhausted. The other compiled cells are fast because the limit was already spent. 0.3.7 increments `FUSED_NORM_HITS` and `STEP_KERNEL_HITS` only when `torch.compiler.is_compiling()` is false.
2. **Zeta init fails on GPU.** `init_mamba2_zeta_` raised "Expected all tensors to be on the same device" if the model was already on CUDA. 0.3.7 moves the spacing vector onto each parameter's device first.
3. **Zeta RoPE table is too short past 512 positions.** Tables built as `sliding_window + 1` (513) indexed out of bounds for a training forward at sequence 1024 and for prefill past 512. 0.3.7 grows the table to the positions that call uses. The flag still defaults off.

## 6. Riemann (RH-inspired) priors ablation

Optional priors in `viesi.reasoning`, measured on an RTX 4090 with VIESI 0.3.6. Training is wikitext-103 for 3,000 steps, seeds 0 and 1. Each cell is the mean of the two seeds; the seeds are in parentheses. Every RH flag still defaults off.

![Validation perplexity and training throughput for VIESI 0.3.6 variants V0 through V3](docs/benchmarks/v036_rh_ablation.png)

| Variant | Features | Val ppl | Throughput |
|---|---|---:|---:|
| V0 | all RH off | 34.58 (34.66 / 34.49) | 60.3K (60,292 / 60,365) |
| V1 | zeta RoPE + zeta Mamba-2 init | 35.50 (35.60 / 35.39) | 59.7K (59,697 / 59,753) |
| V2 | V1 + GUE log-gas loss | 36.06 (36.05 / 36.08) | 55.9K (55,654 / 56,056) |
| V3 | V2 + verifiable depth + 1/2 contraction | 36.14 (36.15 / 36.14) | 48.5K (48,416 / 48,546) |

Eager decode at 4K batch 1, tok/s: off 78.9, V1 69.5, V2 71.7, V3 59.4.

Peak memory at 128K prefill: off 373 MB, V1 783 MB, V2 1,009 MB, V3 1,033 MB. The V1–V3 figures are higher partly because of an oversized RoPE table workaround needed in 0.3.6. That workaround is fixed in 0.3.7, and this ablation was not re-run after the fix.

At this small scale and short training, every RH variant is worse than V0 on both perplexity (+2.7% to +4.5%) and throughput (up to −20%). The features stay off by default. They are priors inspired by the spacing of zeta zeros. The Riemann hypothesis is unproven, and a longer training run was not tested.

## 7. 0.3.3 issues addressed in 0.3.4

The 0.3.3 run left five bugs. 0.3.4 changes the code as follows. Current speed and memory are the 0.3.6 benchmark section.

1. **Single-step kernel layout.** `selective_state_update` is called the way `Mamba2.step` calls it: `x` is `(B, nheads, headdim)`, `dt` is expanded to `(B, nheads, headdim)`, `A` to `(nheads, headdim, d_state)`, `B` and `C` to `(B, ngroups, d_state)`, and `D` to `(nheads, headdim)`. A failure warns once. `VIESI_SSM_STRICT=1` raises. A CUDA test checks that the kernel path is taken when `mamba_ssm` is installed.
2. **Compiled decode.** Conv state, SSM state, and the attention ring (including its scratch buffer) are allocated once and updated in place. `generate(..., compile_decode=True)` marks those buffers static before `torch.compile(..., mode="reduce-overhead")`. A CUDA test checks that compiled and eager decode logits match.
3. **One conv per layer.** The fused causal conv is used when it succeeds. The PyTorch conv runs only as the fallback.
4. **Flash attention with a KV prefix.** A chunk whose queries are the suffix of the keys uses `flash_attn_func` with a causal window, including chunks after the first. SDPA remains the fallback.
5. **Test isolation.** An autouse fixture resets the process-global SSM backend cache, and the CPU backend test forces `VIESI_SSM_BACKEND=pytorch`.

`configs/fast_e2.yaml` lowers the SSM state from 64 to 32 and leaves the attention pattern, window, and chunk size alone. Both configs are in the 0.3.6 benchmark.

## 8. Working guidelines for programming agents (Codex, Grokbot, ...)

1. **Pre-fix check:** Review the directory structure, YAML configuration, and relevant tests before modifying the source code.
2. **Maintain shape & contract:** All model blocks must preserve the dimensions `[batch, seq_len, hidden_dim]` for hidden tensors and return all required telemetry/loss fields.
3. **No hidden fallbacks:** When an external library (such as `safetensors` or `liboqs`) is missing, use an explicit fallback mechanism accompanied by a clear notification or label.
4. **Verification before completion:** Run `python -m pytest` and test `train.py`, `infer.py`, `benchmark.py`, or `hf_export.py` after the update.
