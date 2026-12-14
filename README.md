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

## 5. Working guidelines for programming agents (Codex, Grokbot, ...)

1. **Pre-fix check:** Review the directory structure, YAML configuration, and relevant tests before modifying the source code.
2. **Maintain shape & contract:** All model blocks must preserve the dimensions `[batch, seq_len, hidden_dim]` for hidden tensors and return all required telemetry/loss fields.
3. **No hidden fallbacks:** When an external library (such as `safetensors` or `liboqs`) is missing, use an explicit fallback mechanism accompanied by a clear notification or label.
4. **Verification before completion:** Run `python -m pytest` and test `train.py`, `infer.py`, `benchmark.py`, or `hf_export.py` after the update.
