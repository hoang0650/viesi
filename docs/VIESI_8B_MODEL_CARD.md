---
base_model: Qwen/Qwen3-8B
datasets:
- HuggingFaceFW/fineweb-edu
- nvidia/OpenMathInstruct-2
tags:
- viesi
- gguf
- experimental
---

# VIESI-8B — layerwise checkpoint 19,530

## Model details

An experimental **8,489,181,184-parameter** student initialized from Qwen3-8B at revision `b968826d9c46dd6066d109eabc6255188de91218`. Its 36 layers comprise 32 Mamba-2 layers, sliding MLA at zero-based indices 8 and 26 (window 512), and global MLA at 17 and 35 (latent width 512). Hidden size 4,096; SwiGLU intermediate size 12,288; vocabulary 151,936. This is an unaligned layerwise checkpoint, not an instruction-tuned assistant.

## Uses, risks, and limitations

Intended for research inspection, reproducibility, and native-runtime experiments. Not validated for deployment, high-stakes decisions, untrusted tool use, reliable long-context retrieval, or mathematical proofs. Longer inputs can be processed without accurate recall. Historical RTX 4090 results concern a different v0.3.6 model and do not characterize this checkpoint.

## Training details

2 × H100 SXM 80 GB with NVLink, BF16, 2,048 tokens per rank. Layerwise hidden-state distillation used a frozen teacher, FSDP2, and DCP. No end-to-end distillation, instruction tuning, safety alignment, trained RH variants, or domain LoRA adapters were included.

| Corpus | Tokens consumed | Share |
| --- | --- | --- |
| FineWeb-Edu | 47,996,928 | 60% |
| OpenMathInstruct-2 | 31,997,952 | 40% |
| Dedicated code data | 0 | 0% |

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

The training-mix SHA-256 is `7c14dae881551eeff234433e04f2189892bf4140ca50f747be64af701edeba54`. OpenMathInstruct-2 train revision: `469216e3f46f4dacf476b382e192485ea51a143e`. FineWeb-Edu local shard SHA-256: `1d304006534f5295d01b138f2618e3f66005a29073ae466edcd9c11b1cb44d96`.

## Evaluation

### Prefill on one H100 80 GB

BF16, batch 1, 8,192-token prefill chunks; peak allocated memory excludes allocator reservation. The first 1M attempt timed out; a separate retry completed. The result does not establish flat allocation for other workload shapes or meaningful recall at 1M.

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

### Retrieval and task checks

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

Number-theory scoring was strict integer exact match with greedy decoding and no tools. All 69 runs were scored; the separate NIAH pilot was 0/9. Sanity: **0 passed / 6 failed / 4 manual review / 0 execution errors**; no nonfinite weights after strict load. The WikiText-103 validation download failed, so held-out loss and perplexity are unknown. Controlled RH A/B, learned spectral gates, Lean proof pass rate, and five-domain evaluations were not measured.

### Unreleased development checkpoints (not these weights)

The [saved H100 results and source hashes](benchmarks/evidence/v039_h100_pilots.json) cover two separate development runs. The downloadable GGUF remains **layerwise step 19,530**. The [retrieval audit](V039_RETRIEVAL.md) describes the limits of these measurements.

| Checkpoint | Verified result |
| --- | --- |
| E2E step 10 (one H100, BF16) | The longest tested prompt had 1,048,576 tokens. Prefill took 99.64 s, peak allocated VRAM was 42.50 GiB, and the model generated 12 tokens (4.51 tok/s over 11 cached decode steps). Passkey exact match was 0/12 across 4K–1M, including 0/1 at 1M. |
| E2E step 10, paired 4K/32K holdout | 0/24 exact with ABF/YaRN disabled and 0/24 enabled. This is not a Riemann-prior ablation. |
| Needle-focused E2E step 100 (two H100s, BF16) | Saved after 100 optimizer steps at 4,096 tokens per sequence (1,638,400 tokens processed). Median aggregate throughput: 546.13 tok/s over steps 11–100. Peak allocated training memory: 33.06 GiB per GPU. Final logged loss: 1.0682 (KL + CE, not perplexity). |
| E2E step 100, 4K inline passkey probe | 0/12 exact across three needle depths. The 10/12 gate was not met; retrieval above 4K and the longest executable context remain unmeasured for step 100. |

All 12 step-100 answers had seven digits. Six began with the correct digit and eight were the same wrong string, `7999444`. The format was consistent while the retrieval gate failed. No maximum beyond the 4K test, held-out accuracy gain or post-fix GPU speedup has been established for that pilot.

## How to use the weights

The release artifact is `viesi-8b-layerwise-step19530-bf16.gguf`: native VIESI BF16, 16,994,651,168 bytes (15.83 GiB), with 431 strictly converted tensors. On an x86-64 CPU using 10 configured threads, conversion took 243.42 s; cold reload plus two greedy tokens took 92.34 s; combined conversion/verification peak RSS was 33.30 GiB. Logits were finite. These are smoke measurements, not sustained decode throughput.

Verify the file against the distribution's `SHA256SUMS`. The command below requires the separate native GGUF runtime used for the layerwise conversion, with Python 3.12 and CPU PyTorch 2.8. Run it in that original runtime. The [new schema-1 exporter and verifier](V039_SPECTRAL.md#native-gguf) in this research checkout use the same module name. Compatibility with the distributed step-19,530 file has not been verified.

```bash
python -m pip install -e . gguf==0.19.0 transformers==4.57.6
python -m scripts.qwen3_to_viesi.native_gguf verify ./viesi-8b-layerwise-step19530-bf16.gguf
```

The tokenizer is embedded. Q4_K_M/Q8_0 and llama.cpp/Ollama compatibility were not established. A Hugging Face repository is distribution, not a claim that Transformers or a managed inference endpoint can load the custom GGUF directly.

## Evidence and attribution

`evaluation_summary.json` reports the completed evaluation. Reference inputs:

| Evidence file | SHA-256 |
| --- | --- |
| training_telemetry.json | `08168c97068be0b469e8d270be0ed734d43b32e2f5a5a6da12dbd95416f3b897` |
| measured_vram.json | `725d413f598b4027410961ab66b83df64c9305b67cc10c4c7727c9a927d6970d` |
| measured_niah_riemann_expanded_raw.json | `36556a05a450711b7729bee847f1e2c00422cfa8944a0c291341fab85bca06b1` |
| gguf_cpu_verified.json | `90e442d4dd529cdb0b0b704748605cc7a0f833680d92daf6906b5fc9e4af6dcd` |
| eval_sanity_80m.json | `52df32213cac147925776f7394b1f007f72228259bb88a0999792b5e1fa3d486` |

Architecture and historical comparisons are documented in the [VIESI source repository](https://github.com/hoang0650/viesi). Teacher: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).
