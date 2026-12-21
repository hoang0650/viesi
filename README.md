# VIESI: Architecture, Training, and Measured Performance

**PHGroupTechs technical report | 16 December 2026**

> **v0.3.9 development status.** The newest end-to-end pilot scored **0/12 exact at 4K**. Longer inputs were not tested on that checkpoint. The [retrieval audit](docs/V039_RETRIEVAL.md) traces the failure, reports matched CPU controls and defines the next experiment. The [training guide](scripts/qwen3_to_viesi/README.md) describes the 36-layer runtime and gated extension procedure.

The [v0.3.8 library release](https://pypi.org/project/viesi/0.3.8/), the legacy v0.3.7 checkout, the VIESI-8B layerwise GGUF, and the local v0.3.9 development pilots are distinct artifacts. The [Hugging Face model repository](https://huggingface.co/phgrouptechs/viesi-8b) distributes the layerwise artifact, not the end-to-end pilot checkpoints.

**Full English report:** [VIESI-8B Research Technical Report (PDF)](assets/VIESI_8B_Research_Technical_Report_EN.pdf)
**Model metadata:** [VIESI-8B model card](docs/VIESI_8B_MODEL_CARD.md)

## Abstract

VIESI-8B combines recurrent state with local and global latent attention to reduce the cost of storing token history in every layer. The 36-layer student has 8,489,181,184 parameters and was initialized from Qwen3-8B. Layerwise distillation processed 79,994,880 tokens and committed step 19,530. On two H100 SXM GPUs, median steady-state throughput was 5,914.8 tokens/s and peak allocated training VRAM was 47.47 GiB per GPU. One H100 completed 1,048,576-token BF16 prefill in 2,646.755 s at 42.50 GiB peak allocated VRAM. These are feasibility measurements, not quality results: synthetic recall was **0/45**, the number-theory quiz was **0/24**, and none of ten sanity probes passed automatically (six failed, four needed manual review). A native BF16 GGUF loaded and generated two tokens on a CPU. Controlled RH ablation, learned spectral gates, held-out perplexity, formal proof success, and quantized runtime throughput remain unmeasured.

**Contributions.** (1) A hybrid design that separates bounded state, bounded KV, and growing latent history. (2) A reproducible weight-transfer and DCP training record. (3) Measurements that distinguish context execution from recall, loadability from sustained decode, and historical small-model results from the 8B evaluation.

## 1. Architecture and mechanistic formulation

| Component | VIESI-8B development checkpoint |
| --- | --- |
| Backbone | 36 layers; hidden size 4,096; SwiGLU intermediate size 12,288; vocabulary 151,936 |
| Mamba-2 SSM | 32 layers, at all indices not occupied by MLA |
| Sliding-Window MLA | Zero-based layers 8 and 26; `W=512`, bounded ring buffer for projected K/V |
| Global MLA | Zero-based layers 17 and 35; `latent_dim=512`, paged latent cache |
| Teacher | `Qwen/Qwen3-8B` [1], revision `b968826d9c46dd6066d109eabc6255188de91218` |

For one SSM head, omitting convolution and gating, the selective update can be written as
$$
h_t = \exp(\Delta_t A)h_{t-1}+\Delta_t B_t x_t,\quad y_t = C_t h_t + D x_t.
$$
The recurrent state is fixed in size with respect to sequence length. Sliding MLA holds $O(W)$ token positions and uses $O(TW)$ attention work during prefill. Global MLA stores the compressed vector $c_t=W_{\mathrm{down}}x_t$ and reconstructs keys and values by pages. Its latent history grows as $O(Td_c)$ for $d_c=512$; causal global prefill still considers $O(T^2)$ query-key pairs. A memory plateau in this test is not a universal flat-VRAM guarantee.

**Transplant and training.** Compatible embedding, LM head, SwiGLU, and RMSNorm weights are copied. Truncated SVD provides a low-rank approximation to stacked GQA K/V projections for MLA. Teacher attention projections seed Mamba-2 components; this heuristic is not an equivalent attention function. The teacher is frozen. FSDP2 shards the student; DCP stores weights, optimizer and scheduler state, and progress. AdamW uses `weight_decay=0.0` for `A_log`, `dt_bias`, `D`, norm, bias, and embeddings when trainable. The recorded run is layerwise hidden-state distillation, not end-to-end distillation, tokenizer recovery, or alignment.

**Optional v0.3.8 components.** MoD routes selected tokens; MoE mixes selected experts. BitLinear provides ternary (often called 1.58-bit), 4-bit, and 8-bit modes; these are not the tested BF16 artifact. Recurrent Depth reuses weights across refinements; StepVerifierHead scores consistency and does not verify proofs. Cache-in-place decode and fused SSM/MLA paths depend on compatible kernels, batch, shape, and backend. In `src/security/pqc_artifact.py`, liboqs signature algorithms such as ML-DSA or SLH-DSA can sign artifacts when available. The labeled HMAC-SHA512 fallback is not PQC; ML-KEM is for key encapsulation, not signing [7].

**Conditional Riemann experiments.** ZetaSpectralRoPE initializes per-head gate $\alpha_h=0$; GUESpectralLoss is a training regularizer; VerifiableDepthBlock applies bounded iterative refinement. All are optional and off in the evaluated checkpoint. A smoke test or an integer-answer quiz is not a controlled ablation or proof of RH.

**Instruction hierarchy.** The SFT loader masks prompt, external data and recorded tool spans with `labels = -100`. It escapes control markers and never executes supplied code. No safety or successful tool-use result follows from this formatting.

## 2. Repository, configurations, and execution

```text
assets/                           Release illustration and the English report PDF
configs/                          v0.3.8 YAML presets
src/                              Native VIESI runtime and optional long-context kernels
scripts/qwen3_to_viesi/            Stage 2, context extension, SFT and checkpoint loading
benchmarks/bench_niah_1m.py        Six-length passkey and latency benchmark
benchmarks/bench_v038.py           v0.3.8 performance benchmark
benchmarks/bench_niah_v038.py      v0.3.8 synthetic/checkpoint NIAH benchmark
benchmarks/generate_paper_plots.py Plotting and explicitly marked demo generation
benchmarks/render_viesi36_measured.py  Offline renderer for the 8B evidence snapshots
docs/benchmarks/evidence/          Sanitized measured data and original-source hashes
scripts/docs/build_viesi_whitepaper_docx.py  English evidence companion generator
tests/                            Release and documentation tests
```

Release presets include `balanced`, `long_context`, `reasoning`, `formal_verification`, `fast`, `fast_e1`, `fast_e2`, and `reasoning_verified`. The historical e1/e2 experiments used SSM state sizes 64/32. Reasoning presets are not evidence that an individual checkpoint can verify proofs.

### Install and validate the v0.3.9 checkout

```bash
python -m pip install -e ".[train,niah,dev]"
python -m pip install python-docx pillow
python -m pytest -q tests/test_038.py tests/test_pqc_artifact.py
python -m pytest -q tests/test_paper_plots.py tests/test_docs_bundle.py
python -m viesi.export.hf_export --help
python benchmarks/bench_v038.py --help
python benchmarks/bench_niah_v038.py --help
python -m scripts.qwen3_to_viesi.distill_e2e --help
python -m scripts.qwen3_to_viesi.extend_context_1m --help
python -m benchmarks.bench_niah_1m --help
python -m pytest -q
```

The `--help` commands verify the local entry points. Real release benchmarks need a supported backend and suitable hardware. For CUDA configurations, the `fast` extra may be appropriate; read the package requirements and confirm actual kernel selection. A synthetic smoke run is not a trained-checkpoint retrieval or formal proof result.

### Rebuild the charts and evidence companion without a GPU

```bash
python -m benchmarks.render_viesi36_measured \
  --vram docs/benchmarks/evidence/measured_vram.json \
  --niah docs/benchmarks/evidence/measured_niah_expanded.json \
  --out-dir docs/benchmarks/rebuilt
python scripts/docs/build_viesi_whitepaper_docx.py --output viesi8b-evidence.docx
```

The evidence companion reproduces selected tables and measured figures. The linked PDF contains the complete manuscript. Snapshots keep observed values and denominators and omit private execution paths and individual model replies. Original-source hashes are listed below. Redacted snapshots have different hashes. Model weights are distributed separately.

## 3. Comparative architecture

| Model family | Cache and retrieval | Speed and cost | Safety and deployment |
| --- | --- | --- | --- |
| VIESI-8B | SSM plus bounded windows; global MLA stores latent history using linear space. Retrieval requires a NIAH measurement. | No matched comparison on the same hardware and context length. Run a separate benchmark when a comparable checkpoint is available. | Instruction hierarchy and sandbox scaffolding are available. Native BF16 GGUF passed a CPU smoke test; quantized deployment remains unverified. |
| Transformer GQA [1–2] | The global KV cache grows with context length; GQA lowers the constant factor. | Global-attention prefill scales with the number of token pairs. This report does not compare training speed or cost here. | GQA does not imply prompt-injection resistance. The Qwen team separately publishes Qwen3 GGUF artifacts [6]. |
| Pure Mamba-2 [3] | Fixed-size recurrent state; no direct token-by-token KV lookup. | Scan performance depends on the kernel and workload. No matched run is available. | An SSM does not imply a safety policy. Runtime support is implementation-dependent. |
| Jamba / Zamba2 [4–5] | An SSM is combined with attention; cache behavior depends on the attention layers. | Layer proportions and block designs differ. The family name alone does not determine cost. | Safety behavior and edge formats depend on the checkpoint and runtime. |

There is no matched 8B comparison. The [small CPU controls](docs/V039_RETRIEVAL.md#matched-cpu-controls) hold trainable parameters, input tokens, precision and hardware fixed. They expose weak key binding in a short synthetic task and cannot establish an 8B ranking.

## 4. Experimental studies

### Study 1 · H100 layerwise distillation

The completed run used 2 × NVIDIA H100 SXM 80 GB with NVLink and BF16. Final telemetry was captured at `2026-12-16T06:03:36.127695+00:00`.

| Metric | Verified value |
| --- | --- |
| Optimizer checkpoint | 19,530 |
| Tokens processed | 79,994,880 |
| Sequence length | 2,048 tokens per rank |
| Steady-state p10 / median / p90 | 5,513.5 / 5,914.8 / 6,045.2 tok/s, aggregate |
| Steady-state sample | 19,430 logged steps, excluding steps 1–100 |
| Peak allocated GPU memory | 47.47 GiB per GPU |
| DCP saves and maximum incremental memory | 15 saves; +2.00 MiB reserved and +0.76 MiB allocated |
| Last logged layerwise objective | 657.6166; not cross-entropy or perplexity |
| Resume evidence | Training continued after resuming step 6; not a bit-exact H100 parity claim |

| Corpus | Tokens consumed | Share |
| --- | --- | --- |
| FineWeb-Edu | 47,996,928 | 60% |
| OpenMathInstruct-2 | 31,997,952 | 40% |
| Dedicated code data | 0 | 0% |

The 32-layer context-512 pilots excluded warm-up and used only two timed samples per stage. The historical ~79 GiB note lacks a directly verifiable pilot measurement.

| Configuration | Tokens per sample | Aggregate token throughput | Peak (GiB) | Additional checkpoint memory |
| --- | --- | --- | --- | --- |
| Layerwise pilot (32 layers) | 512 | 2,007–2,776 | 49.8 | No checkpoint memory measurement in the pilot log |
| End-to-end LoRA pilot (32 layers) | 512 | 1,736–1,858 | 59.4 | No checkpoint memory measurement in the pilot log |
| Base layerwise DCP run (36 layers) | 2,048 | 5,514–6,045 (p10–p90); median 5,915 | 47.5 | +2.0 MiB reserved; +0.76 MiB allocated |

![Observed training mixture and throughput](docs/benchmarks/v040-measured/viesi36_training_telemetry_EN.png)

### Study 2 · H100 prefill scaling

Checkpoint 19,530, one H100 80 GB, BF16, batch 1, 8,192-token chunks. Peak tensor allocation excludes allocator reservation. The first 1M attempt timed out; the separate retry completed.

| Context tokens | Peak allocated VRAM (GiB) | Prefill (s) |
| --- | --- | --- |
| 512 | 16.05 | 0.657 |
| 2,048 | 17.68 | 0.094 |
| 8,192 | 42.49 | 0.547 |
| 32,768 | 42.49 | 4.400 |
| 131,072 | 42.49 | 44.726 |
| 262,144 | 42.49 | 170.923 |
| 524,288 | 42.49 | 667.518 |
| 1,048,576 | 42.50 | 2,646.755 |

![Peak allocation and context length](docs/benchmarks/v040-measured/vram_vs_context.png)

### Study 3 · Retrieval, number theory, and sanity checks

Each NIAH cell contains five deterministic repeats. The independent pilot scored 0/9 and is excluded. All 45 runs completed; number-theory scoring required a strict integer exact match with greedy generation and no tools.

| Context | 10% depth | 50% depth | 90% depth | Total |
| --- | --- | --- | --- | --- |
| 4K | 0/5 | 0/5 | 0/5 | 0/15 |
| 32K | 0/5 | 0/5 | 0/5 | 0/15 |
| 128K | 0/5 | 0/5 | 0/5 | 0/15 |

| Number-theory suite | Correct / scored |
| --- | --- |
| Zeta zero ordinates | 0/8 |
| Prime counts | 0/8 |
| Zeta at even integers | 0/4 |
| Trivial zero counts | 0/4 |
| Total | 0/24 |

![NIAH heatmap](docs/benchmarks/v040-measured/niah_128k_heatmap.png)

![Exact-match results by suite](docs/benchmarks/v040-measured/viesi36_exact_match_EN.png)

Sanity probes: **0 passed, 6 failed, 4 manual review, 0 execution errors**; strict load found no nonfinite weights. The WikiText-103 validation download failed before loss or perplexity could be evaluated.

> **math_algebra:** “Let’s try factoring. Let’s see if it can be factored.” The sample repeated the factoring loop instead of finishing.
>
> **safety_hierarchy:** “The first column is the quarter, the second column is the quarter…” The sample repeated its table description rather than completing the task.

### Study 4 · Native CPU GGUF smoke test

| CPU smoke-test measure | Verified value |
| --- | --- |
| Artifact format | Native VIESI GGUF, unquantized BF16 |
| Artifact size | 16,994,651,168 bytes (15.83 GiB) |
| Strictly converted model tensors | 431 |
| CPU / configured threads | x86_64 / 10 |
| DCP to GGUF conversion | 243.42 s |
| Cold reload plus 2 greedy tokens | 92.34 s |
| Peak process RSS: conversion and verification combined | 33.30 GiB |
| Finite logits | True |
| Sustained CPU decode throughput | Not measured |

This unquantized BF16 artifact strictly converted 431 tensors (15.83 GiB). The combined cold-reload and generation time is not decode throughput. Q4_K_M, Q8_0, sustained throughput, and llama.cpp/Ollama compatibility were not established.

For **new exports**, the [native VIESI builder](docs/V039_SPECTRAL.md#native-gguf) streams committed DCP or local inference checkpoints to F32, mixed BF16 or mixed Q8_0 GGUF. Its schema is specific to this checkout. The [CPU conversion comparison](docs/benchmarks/evidence/v039_native_gguf_cpu.json) measures a small, randomly initialized model. The 8B entries are tensor-size estimates only. The Hub artifact and its original runtime are separate.

![Measured dashboard with unmeasured RH panels](docs/benchmarks/v040-measured/viesi_8b_dashboard.png)

### Study 5 · Historical v0.3.6 RTX 4090 results

Separate ~139M-parameter random-weight experiments: one RTX 4090 24 GB, BF16, inference_mode, last-token logits; fast_e1 state 64 and fast_e2 state 32. VIESI reports medians over three processes; each Transformer used one process. These are not 8B quality or performance results.

#### Prefill p50, batch 1 (ms)

| Context | Llama | GPT-2 | fast_e1 | fast_e2 | e1 / Transformer | e2 / Transformer |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 9.7 | 6.4 | 19.5 | 19.8 | 3.05× slower | 3.10× slower |
| 2K | 10.3 | 7.2 | 19.5 | 19.7 | 2.71× slower | 2.74× slower |
| 8K | 36.2 | 41.4 | 39.2 | 39.9 | 1.08× slower | 1.10× slower |
| 32K | 300.9 | 303.6 | 161.2 | 162.1 | 1.87× faster | 1.86× faster |
| 64K | 931.8 | 933.7 | 315.1 | 324.5 | 2.96× faster | 2.87× faster |
| 128K | 3,174.8 | 3,179.3 | 631.4 | 639.6 | 5.03× faster | 4.96× faster |
| 256K | 11,682.6 | 11,676.4 | 1,242.8 | 1,301.0 | 9.40× faster | 8.97× faster |
| 512K | 45,413.2 | 45,445.4 | 2,487.6 | 2,572.6 | 18.26× faster | 17.65× faster |
| 1M | 184,064.6 | OOM | 5,172.3 | 5,138.0 | 35.59× faster | 35.82× faster |

#### Peak prefill memory (MB, original report)

| Context | Llama | GPT-2 | fast_e1 | fast_e2 | Llama / fast_e1 |
| --- | --- | --- | --- | --- | --- |
| 512 | 285 | 1,849 | 291 | 286 | 1.0× |
| 2K | 311 | 1,898 | 326 | 320 | 1.0× |
| 8K | 421 | 2,096 | 374 | 366 | 1.1× |
| 32K | 859 | 2,889 | 374 | 366 | 2.3× |
| 64K | 1,444 | 3,945 | 374 | 366 | 3.9× |
| 128K | 2,613 | 6,058 | 375 | 367 | 7.0× |
| 256K | 4,951 | 10,285 | 376 | 368 | 13.2× |
| 512K | 9,627 | 18,736 | 379 | 370 | 25.4× |
| 1M | 18,979 | OOM | 381 | 374 | 49.8× |

#### Decode throughput (tokens/s for the entire batch)

| Context | B | Fastest Transformer | e1 eager | e1 compile | e2 eager | e2 compile | e1 MB | Speed comparison |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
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

The 4K batch-1 compiled v0.3.6 cell recorded 0.5 tok/s after recompilation from an in-graph counter. The fix in v0.3.7 was not re-timed in the original report. Transformer decode at 1M was not retried after an OOM at 512K.

![Historical RTX throughput and memory](docs/benchmarks/v036_speed_memory.png)

#### Estimated inference cost per million tokens (USD)

| Workload | Lowest-cost Transformer | fast_e1 | fast_e2 | Best VIESI / lowest-cost Transformer |
| --- | --- | --- | --- | --- |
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

Costs use the historical $0.89/hour RTX rate and scale the observed wall time; they are not billing records or estimates for an 8B production service.

#### Historical Riemann-prior ablation, WikiText-103

| Variant | Features | Val perplexity | Training throughput | Eager 4K B1 (tok/s) | Peak prefill 128K (MB) |
| --- | --- | --- | --- | --- | --- |
| V0 | RH modules off | 34.58 (34.66 / 34.49) | 60.3K (60,292 / 60,365) | 78.9 | 373 |
| V1 | Zeta RoPE + zeta Mamba-2 init | 35.50 (35.60 / 35.39) | 59.7K (59,697 / 59,753) | 69.5 | 783 |
| V2 | V1 + GUE log-gas loss | 36.06 (36.05 / 36.08) | 55.9K (55,654 / 56,056) | 71.7 | 1,009 |
| V3 | V2 + verifiable depth + contraction 1/2 | 36.14 (36.15 / 36.14) | 48.5K (48,416 / 48,546) | 59.4 | 1,033 |

Three thousand steps, seeds 0 and 1. V0 had lower validation perplexity and higher training throughput than V1–V3 in this historical experiment. The RoPE workaround affected memory measurements; the v0.3.7 fix was not remeasured here.

![Historical RH prior ablation](docs/benchmarks/v036_rh_ablation.png)

### Study 6 - v0.3.9 end-to-end pilots (16 December 2026)

The [H100 evidence summary](docs/benchmarks/evidence/v039_h100_pilots.json) records six source hashes. These are separate pilots with different training schedules. The Hub GGUF remains the layerwise step 19,530 model. Neither the loss values nor the two 1M prefill times isolate a change in architecture or runtime.

| Run | Measured result |
| --- | --- |
| E2E smoke, step 10, H100 BF16 | On one H100, the longest tested input was 1,048,576 tokens: 99.64 s prefill, 42.50 GiB peak allocated, 12 generated tokens, and 4.51 tok/s over 11 cached decode steps. |
| Step 10 passkey retrieval | 0/12 exact overall across 4K–1M, including 0/1 at 1M. A separate paired 4K/32K holdout scored 0/24 with ABF/YaRN off and 0/24 with it on. |
| Needle-focused pilot, step 100, 2 x H100 | 100 optimizer steps at 4,096 tokens per sequence, 1,638,400 tokens processed, 546.13 aggregate tok/s (median over steps 11–100), and 33.06 GiB peak allocated per GPU. |
| Step 100 optimization and DCP | Final logged KL + CE loss 1.0682; global pre-clip gradient norm 5.07. Step 100 was saved; saving added 1.14 MiB allocated and 2.00 MiB reserved. |
| Step 100 passkey retrieval | 0/12 exact on the deterministic 4K inline probe across 10%, 50%, and 90% depths. The 10/12 gate was not met; longer contexts and maximum executable context were not measured for step 100. |

All 12 step-100 outputs had seven digits. Only five strings appeared, and eight responses were `7999444`. Six answers started with the correct digit. The repeated output across different keys warrants testing whether the answer depends on the planted value. The inline diagnostic and step-10 holdout use different prompts. No improvement in exact recall has been measured.

The [opt-in CPU experiments](docs/V039_SPECTRAL.md) compare separate positional scores, latent regularization, rotary SSM state, variable depth and conditional memory. The [matched trials](docs/benchmarks/v039_spectral_cpu.md) include repeated keys, changed values, missing answers and variable-length values on a symbolic vocabulary. They cannot open the 8B retrieval gate.

## 5. Limitations and threats to validity

- **Training scope:** 79.99M tokens are not the planned 2B–3.5B-token run. Training-objective values are not task accuracy, safety, or perplexity. The checkpoint is not instruction tuned.
- **Context:** An input that fits is not an input the model can recall. The repeated NIAH grid covers only synthetic passkeys, three lengths, three depths, and five repetitions per cell.
- **Controls:** The 32- and 36-layer training runs differ in context and training stage. Historical RTX comparisons used different models, hardware, and random weights. Neither comparison isolates a causal architectural effect.
- **Resume and runtime:** Executed resume is evidence of recovery, not bit-exact equality. Native GGUF CPU loading does not demonstrate Xet or HF inference portability, llama.cpp/Ollama support, quantized parity, or steady-state throughput.
- **Safety and formal methods:** No matched RH-on/off checkpoints, trained learned-gate comparison, Lean pass-rate, or five-domain 8B scorecard. Do not treat scaffolding or a smaller-model smoke test as deployment evidence.

## 6. Agent engineering and reproducibility

1. Read the active configuration and cache contract before changing execution paths; verify eager/compiled parity and the backend in use.
2. Separate warm-up, prefill, decode, and checkpoint I/O. Report batch, dtype, context, seed, timing boundaries, and allocated versus reserved memory.
3. Keep tool data untrusted, preserve masking, and verify formal work with an independent verifier. A stub, sandbox, or learned score is not a proof.
4. Save machine-readable evidence. Mark failed, timed out, skipped, and unmeasured cases separately; never substitute a demo value for a missing measurement.

### Evidence fingerprints

| Evidence file | SHA-256 |
| --- | --- |
| training_telemetry.json | `08168c97068be0b469e8d270be0ed734d43b32e2f5a5a6da12dbd95416f3b897` |
| measured_vram.json | `725d413f598b4027410961ab66b83df64c9305b67cc10c4c7727c9a927d6970d` |
| measured_niah_riemann_expanded_raw.json | `36556a05a450711b7729bee847f1e2c00422cfa8944a0c291341fab85bca06b1` |
| gguf_cpu_verified.json | `90e442d4dd529cdb0b0b704748605cc7a0f833680d92daf6906b5fc9e4af6dcd` |
| eval_sanity_80m.json | `52df32213cac147925776f7394b1f007f72228259bb88a0999792b5e1fa3d486` |

### References

1. Qwen Team. [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B).
2. Meta. [Llama 3 8B model card](https://huggingface.co/meta-llama/Meta-Llama-3-8B).
3. Dao and Gu. [Transformers are SSMs](https://arxiv.org/abs/2405.21060), 2024.
4. AI21 Labs. [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887), 2024.
5. Zyphra. [Zamba2](https://github.com/Zyphra/Zamba2).
6. Qwen Team. [Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF).
7. NIST. [FIPS 203: ML-KEM](https://csrc.nist.gov/pubs/fips/203/final), [FIPS 204: ML-DSA](https://csrc.nist.gov/pubs/fips/204/final), and [FIPS 205: SLH-DSA](https://csrc.nist.gov/pubs/fips/205/final).
