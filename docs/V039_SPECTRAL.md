# VIESI 0.3.9 CPU experiments and native GGUF

**Keep the 8B retrieval gate closed.** The [stored H100 evidence](benchmarks/evidence/v039_h100_pilots.json) records 1,638,400 tokens through step 100, 546.13 aggregate tok/s over steps 11–100 and 33.06 GiB allocated per H100. The 4K probe had 12/12 seven-digit outputs, 6/12 correct first digits, 8/12 copies of `7999444` and **0/12 exact**. No longer prompt was tested for that checkpoint. The step-10 measurements and the layerwise step-19,530 Hub file have separate provenance.

The experiments here ran on CPU. They provide no new 8B evidence, mathematical result about the Riemann hypothesis, hardware speedup guarantee or permission to scale the context. The [architecture audit](V039_RETRIEVAL.md) describes the original 4K passkey and matched backbone trials.

## Native GGUF

Run from the source checkout with this project installed. The commands use a **trusted local** training root, an explicit DCP step directory or a directory containing `viesi_weights.pt` and `viesi_config.json`. DCP metadata uses Python deserialization. Keep untrusted checkpoints out of the converter.

```bash
python -m pip install gguf==0.19.0
python -m scripts.qwen3_to_viesi.native_gguf estimate-8b
python -m scripts.qwen3_to_viesi.native_gguf convert ./checkpoint ./viesi-bf16.gguf --format bf16
python -m scripts.qwen3_to_viesi.native_gguf convert ./checkpoint ./viesi-q8.gguf --format q8_0
python -m scripts.qwen3_to_viesi.native_gguf verify ./viesi-q8.gguf --ids 1 2 3
```

These are usage examples. Use a new filename for each conversion. A training root follows its version-2 `resume.json` pointer, even if newer uncommitted steps exist. An explicit step needs its saved configuration locally or in the parent. Supply `--config-dir` only for a missing sidecar or an identical configuration. The optional `--tokenizer path/to/tokenizer.json` embeds the supplied JSON as native metadata. Verification operates on token IDs and checks finite logits through prefill and cached decode. It does not verify tokenizer identity.

The writer validates model keys and shapes against a meta-device skeleton. For DCP it reuses the shard metadata, plans one destination tensor at a time and skips optimizer state. For local inference weights it uses a memory map. It writes aligned payloads in blocks of at most 1,048,576 elements and checks for nonfinite values. A temporary file in the destination directory is published only after all tensors are written. Source shards, the current tensor, memory-mapped pages, library workspaces and metadata can still contribute to peak memory. Large-checkpoint peak RSS remains unmeasured.

| Storage | Matrix policy | Other parameters | 8B tensor bytes, estimated |
|---|---|---|---:|
| F32 | FP32 | FP32 | 33,956,724,736 |
| BF16 | BF16 | FP32 | 16,980,279,296 |
| Q8_0 | 32-value blocks, BF16 fallback for unaligned rows | FP32 | 9,022,570,496 |

The 36-layer meta configuration has 431 tensors with 8,489,181,184 elements. The two mixed formats keep 241 tensors in FP32, including convolution kernels, norms, decay parameters, biases and gates. The other 190 matrices all have aligned widths on this 8B configuration. Estimated tensor storage falls by 46.86% from mixed BF16 to Q8_0. Metadata, padding and tokenizer bytes are additional.

**Deployment limits.** This is native VIESI schema 1 on little-endian hosts. Use `load_gguf(path)` from the same module. The CPU reader expands BF16 and Q8_0 into FP32, so an 8B load requires room for roughly 31.62 GiB of FP32 weights plus runtime memory. This is a storage experiment. Compatibility with the older Hub schema, llama.cpp, Ollama, Q4_K_M and true quantized execution remain unverified. The checks here never modify the published artifact.

### CPU conversion measurements

The [conversion report](benchmarks/evidence/v039_native_gguf_cpu.json) uses a 1,060,376-parameter random model with four layers, both MLA paths and Mamba-2. One warm-up precedes three timed builds per format in rotating order. Each file omits the tokenizer. The comparison uses 16 prompts of length 64 and eight generated tokens per prompt. Aligned top-1 uses the original model's prefixes. Independent generation allows an early error to change subsequent tokens.

| Format | File bytes | Median build | Max absolute logit error | Aligned top-1 | Independent greedy agreement |
|---|---:|---:|---:|---:|---:|
| F32 | 4,247,072 | 38.39 ms | 0 | 128/128 | 128/128 |
| BF16 | 2,131,488 | 47.68 ms | 0.00678 | 128/128 | 128/128 |
| Q8_0 | 1,139,872 | 55.73 ms | 0.01796 | 127/128 | 121/128 |

BF16 is the default for preserving predictions. Q8_0 produced a 46.52% smaller test file and took longer to build. The historical 8B BF16 build used a separate runtime, hardware and checkpoint. These times cannot be compared to its 243.42 s conversion.

## Closed-record recall

Use this API only for delimited records and exact keys. Each record has a reserved marker, a fixed-width key, a separator, one or more value tokens and an EOS marker. Keep those delimiters out of keys and values. Pass the history separately from the query. A key may contain several tokens. For a key width of `k`, set `order=k+1` to include the separator and set the window large enough for the longest key, separator and value. Reserve a distinct query marker. Reapply the runtime policy after loading a checkpoint or GGUF and start a new cache after changing it.

```python
import torch
from viesi.model.viesi_model import ViesiClient

# model is an evaluated CPU ViesiModel with Global MLA retrieval heads.
model.configure_ngram_memory(gain=16., order=2, window=10, copy_gain=12., latest=True)
client = ViesiClient(model)
history = torch.tensor([[3, 7, 5, 22, 1, 3, 7, 5, 24, 25, 1]])
keys = torch.tensor([[7]])
answers = client.lookup_records(history, keys, record=3, query=4, separator=5,
                                eos=1, max_new_tokens=8)
```

With `latest=True` the final Global MLA reader matches the longest exact suffix between the minimum order and the window. Ties favor the latest occurrence. An older, longer match can beat a newer partial match. Only the selected continuation gets the additive attention prior. Its probability mass can increase the corresponding vocabulary logit. No match leaves logits unchanged. This is an explicit CPU inference aid and uses additional token history. It does not train the projections.

`lookup_records` checks the complete key and presence of a terminated, nonempty value in the supplied history. It returns `None` without generation for a missing key. On hits it returns generated IDs through EOS or the generation budget. Reject unterminated output in an application that needs a complete value. The membership check assumes a well-formed record collection and cannot decide whether arbitrary text answers a natural-language question. Generic generation has no closed-world rejection rule.

### Evidence and limits

Both seeds used 24,028 parameters and 256 optimizer updates. Training and evaluation split all key/value pairs by a deterministic residue, including distractors and superseded values. Each evaluation prompt contains a single needle or four records. A changed value supersedes the old one. MQAR re-queries all four keys from the same context independently. Exact match requires the entire sequence and its terminator. The two model seeds share the same held-out prompts.

In the [reader comparison](benchmarks/v039_spectral_cpu.md), each seed scored 0/12 on 4K single-needle recall without a reader and 0/12 with the previous unique-match reader. With the latest-suffix reader each scored 12/12, including the end marker. Raw abstention on missing keys was **0/12** at 4K. The reader raised 4K cache tensor payload from 64.344 to 72.361 bytes per prompt token. One-token cached decode fell from 246 to 202 tok/s for seed 73 and from 239 to 118 tok/s for seed 101. The terminal reader skips unused prefill queries, so prefill throughput and decode throughput should be interpreted separately.

On a [second set of prompts](benchmarks/evidence/v039_closed_lookup_cpu.json), the closed-record API was tested before export and again after BF16 and Q8_0 reload. Each of the two seeds produced the following results at 4,096 symbolic tokens. Reader options were explicitly reapplied after loading. The counts are per seed and storage choice, on the same 96 prompts.

| 4K test | FP32 | Mixed BF16 GGUF | Mixed Q8_0 GGUF |
|---|---:|---:|---:|
| Single seven-digit needle | 12/12 | 12/12 | 12/12 |
| Four keys, independent queries | 48/48 | 48/48 | 48/48 |
| Repeated identical fact | 12/12 | 12/12 | 12/12 |
| Changed value, latest required | 12/12 | 12/12 | 12/12 |
| Missing key, raw model abstention | 0/12 | 0/12 | 0/12 |
| Missing key, explicit API rejection | 12/12 | 12/12 | 12/12 |
| False rejection on present keys | 0/84 | 0/84 | 0/84 |

The 84 answerable queries included 19 one-digit, 31 three-digit and 34 seven-digit answers. The compact trial files were 52,704 and 31,552 bytes. A check for explicit key membership explains the improvement on missing answers. The symbolic records share exact token spans with their queries. Neither these records nor the 64-symbol vocabulary represent the original Qwen-tokenized 8B probe.

## Spectral modules

All new options default to off. Default sidecars omit the additional fields. The existing experimental whole-head RoPE, previous GUE objective and legacy verifier remain separate. The new trials require `use_mod=False` and disabled or token-local refinement to exclude sequence-wide routing. Use the native unsharded training path. The distributed stage and Ulysses paths reject incompatible configurations so they cannot silently bypass the selected algorithm. The original exact-resume and gate checks remain in place.

| Option | Operation | Matched control and costs |
|---|---|---|
| `spectral_rope="zeta"` | A positional score from a per-head query and shared key is added only at Global MLA layers, 17 and 35 on 8B. Compressed latents stay unrotated. Each gate starts at sigmoid(−4). | `"standard"` and `"random"` use the same projections and parameter counts. The random grid uses fixed irrational spacings. All three use the portable tiled path with unequal QK and V widths. |
| `spectral_loss="gue"` | FP32 eigenspectrum of the latent-row Gram matrix, 512 × 512 on 8B. Jitter separates ties. Clamped normalized adjacent gaps feed the spacing loss. A failed or nonfinite eigensolve falls back to the squared Frobenius penalty. | `"orthogonal"` uses the same Gram matrix and cadence. Pass a one-based `optimizer_step` to the labeled model forward or `ViesiClient.fit_step`. Reuse the same step across accumulated microbatches and restore it from progress. The default interval is 32 and the weight is 0.01. |
| `complex_ssm="zeta"` | Real pairs encode complex channels. Each step rotates the previous state by Δω and multiplies it by exp(−Δσ), with σ in [0.25, 0.75]. The additive input is ΔBx. | Real Mamba-2 and `"standard"` linear frequencies use the same parameters and state width. Rotations add work. The Mamba decay, bias, skip and norm parameters stay FP32 with zero decay. |
| `recurrent_depth.enable_contraction_exit=True` | Enable recurrent depth and use a per-token residual ratio below 0.95 after at least two updates. Only remaining rows execute later updates. | `recurrent_depth.enable_fixed_depth=True` uses the same cell for every step. Both bypass sequence pooling. Dynamic compaction has a cost. |
| `CausalSparseIndex(use_prime_moduli=True)` | A separate helper reads the previous position before writing each full key tag. The number of operations per key is constant for a fixed table count. | Composite moduli use identical storage. This helper is independent of the suffix reader and has no learned parameters or language-model loss. |

Zeta ordinates use the stored eight-decimal table and a consistency check against `mpmath` when installed. Positional frequencies share a log-frequency range. The precomputed FP32 sine and cosine tables grow on demand and are excluded from checkpoints. `spectral_rope_dim` defaults to 8. A fixed `spectral_rope_scale` divides the angles, so 256 maps a 1,048,576-position grid to the 4,096-position scale. That mapping has no measured quality guarantee. The ablations use scale 1. The decoupled branch excludes simultaneous content RoPE.

For checkpoint migration, initialize and train a fresh positional branch or depth cell with its own matching configuration. They introduce new keys. Complex state retains tensor shapes but changes recurrence semantics. A change of experiment requires a new training run and the corresponding sidecar. Never relax strict resume to substitute weights.

### Matched CPU trials

See the [full tables](benchmarks/v039_spectral_cpu.md) and [raw measurements](benchmarks/evidence/v039_spectral_cpu.json). Each arm used seeds 73 and 101, FP32, a single CPU thread, the same synthetic batches per seed and 272,640 input positions per run including answer padding. The 64-token prompt length was evaluated at 64, 256 and 512 tokens. Only the real baseline and its two inference readers also ran at 4,096. Throughput excludes four training warm-ups. Timings on a shared desktop are descriptive. Ideal full-forward FLOPs exclude backward, optimizer, eigensolver, indexing and implementation overhead. Cache bytes count live tensors, excluding Python objects and rotary tables.

* Every spectral training arm scored zero exact seven-digit NIAH across the tested lengths. The specific `7999444` string never appeared in these tiny trials, including the controls. Other repeated outputs persisted. No learned retrieval advantage was demonstrated.
* GUE and orthogonality ran eight times per training run. Effective ranks were 13.70 and 13.88 with GUE versus 14.94 and 14.98 with orthogonality. The spacing objective did not increase rank here.
* At 64 tokens contraction reduced mean depth from 4 to 2.08 and 2.02. Estimated refinement projection work fell 47.9% and 49.6%. Across the three lengths and two seeds MQAR exact fell from 7 to 2 out of 288. This trade-off argues against enabling early exit by default.
* At equal 8,128-byte index capacity, prime moduli reduced joint fingerprint collisions from 517 to 121. Delayed exact reads fell from 2,942 to 2,923 of 4,096. Both had 7,684 individual slot collisions and zero false hits. Fewer joint collisions did not guarantee more hits.

The next controlled benchmark needs a separately authorized 8B run. Compare the unchanged checkpoint with one intervention at a time on identical tokens, precision, hardware and checkpoint steps. Require at least 10/12 on the original 4K inline probe, then check unseen 4K keys, conflicts, missing answers, ordinary held-out loss, throughput and peak memory before considering 32K. Record raw generation and any explicit reader results separately. No 32K–1M extension is authorized by these CPU trials.

## Reproduction

```bash
python -m benchmarks.bench_spectral --output outputs/v039_spectral_cpu.json --steps 256 --interval 32 --samples 12 --seeds 73 101 --memory-4k
python -m benchmarks.bench_closed_lookup --output outputs/v039_closed_lookup_cpu.json --gguf
python -m benchmarks.bench_native_gguf --output outputs/v039_native_gguf_cpu.json
python -m pytest -q tests --tb=short -rs
```
