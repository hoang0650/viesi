# Changelog

## 0.3.9 (development)

- Add optional chunked Global MLA paths, FlashAttention dispatch and FP8 latent KV cache. Legacy configurations retain their prior positional behavior.
- Add optional local Qwen RoPE, global ABF/YaRN, and a slow-head initialization experiment. A configured context length is not a validated memory horizon or recall guarantee.
- Add source-distributed FSDP2 end-to-end KL/CE distillation, DCP stage transition and resume, sequence-parallel context curriculum, and answer-only masked SFT.
- Fix truncated logit suffixes across chunks, dynamic window storage retention, single-token reference state precision, width-one convolution history and RNG changes during kernel selection.
- Remove redundant sparse KL/CE tiles and single-tile recomputation. Reject changed AdamW tensor shapes, dtypes and stage configurations on resume. Recheck the source retrieval gate for long SFT.
- Add bounded passkey evaluation, matched tiny CPU controls and a [retrieval audit](docs/V039_RETRIEVAL.md). Step 100 scored 0/12 at 4K. An older step-10 H100 case completed 1M prefill in 99.64 s and missed the key. No trained weights are included.

## 0.3.8

- Store projected K/V in the static MLA ring. Use FlashAttention KV-cache decode when supported and a PyTorch SDPA fallback without changing model parameter keys.
- Default and fast presets use 8192-token prefill chunks; a prompt within that limit uses one forward. Fresh prefill writes only the projected tail and normalizes/projects only requested logit positions.
- Keep the v0.3.7 x-only causal convolution. On supported CUDA Mamba, fuse gating into the combined scan; the upstream split-conv-scan kernel would also convolve and activate B/C and is not a drop-in replacement.
- Add bf16 prefill parity, ring wraparound and fullgraph tests plus a separate CUDA acceptance benchmark. No new GPU throughput measurements are claimed.

## 0.3.7

- `FUSED_NORM_HITS` and `STEP_KERNEL_HITS` increment only outside `torch.compile`. On the 0.3.6 RTX 4090 run the fused-norm counter changed inside the compiled decode graph, so Dynamo recompiled every step at 4K batch 1 (0.5 tok/s in that table). The GPU speed after this guard has not been measured.
- `init_mamba2_zeta_` moves the spacing vector onto each parameter's device before using it, so the init runs after the model is already on CUDA.
- Zeta RoPE, when the flag is on, grows `rope_cos` / `rope_sin` to the positions that call uses (and onto that tensor's device). A table built as `sliding_window + 1` no longer indexes out of bounds at sequence 1024. The flag still defaults off. Growth is eager-only so the compiled one-token path does not call `.item()`.
- No new speed claim. The README benchmark is still the 0.3.6 measurement.

## 0.3.6

- `fused_rms_norm` no longer passes `eps=None` into Triton. `nn.RMSNorm(d)` has `eps is None`; the call now uses `norm.eps` or `torch.finfo(x.dtype).eps`, and the norms that feed this helper are built with `eps=1e-6`. A Triton failure disables the fused path once and warns once. `VIESI_SSM_STRICT=1` raises. This is the suspected cause of the measured 0.3.5 slowdown (prefill about 5.5–8.8× slower than 0.3.4, decode 4.4 tok/s eager and 0.13 compiled at 4K batch 1). The speed of this fix has not been measured on a GPU.
- Zeta RoPE, when enabled, is applied on the full forward and on chunked prefill as well as on the one-token ring step. It stays off by default.
- `enable_gue_loss` adds the GUE penalty on the MLA latent rows during training even when verifiable depth is off, so it is not dropped by a zero verifier weight. The 1/2 contraction penalty still runs only inside verifiable depth, and `configs/reasoning_verified.yaml` keeps `verifier_loss_weight: 0.10` so those losses are not multiplied by zero.
- No new speed claim. The 0.3.4 tables in the README are unchanged.

## 0.3.5

- Mamba-2 layers have a learnable `dt_bias` (inverse-softplus of a log-uniform dt in `[0.001, 0.1]`). The single-token kernel receives that bias expanded over the head dimension with `dt_softplus=True`. Old checkpoints load with the module's default if `dt_bias` is absent. The call is wrapped as `viesi::ssm_step` (`mutates_args=("state",)`) when `torch.library.custom_op` is available.
- Decode attention uses a fixed window buffer, a `cache_pos` tensor of shape `(1,)`, and a `valid_pos` buffer. It does not read a Python length. `compile_decode` still marks those tensors static.
- Query and latent down-projections in sliding-window attention are one linear. CUDA inference can use Triton's RMSNorm for the same pre-norm formula. `mamba_split_conv1d_scan_combined` is not the default: that kernel convolves `x`, `B`, and `C` together, and this block convolves `x` only.
- Optional `viesi.reasoning` (flag `enable_verifiable_depth`, default off): shared refinement cell, PonderNet halting, statement-anchor alignment, and a bounded trace of per-step scores. Untrained heads do not verify anything. Preset: `configs/reasoning_verified.yaml`.
- Optional Riemann-hypothesis-inspired priors in `viesi.reasoning.riemann_priors` (each flag default off): a table of the first 1024 zero ordinates, a GUE log-gas penalty, zeta RoPE frequencies, zeta init of `A_log` / `dt_bias`, and a 1/2-style contraction penalty. These are priors, not a proof, and they are unmeasured until trained. No sparse zeta-gap attention mask.
- `benchmarks/ablation_035.py` describes variants V0–V3. It does not run a benchmark unless `--run` is passed, and `--run` only builds the model.
- The 0.3.3 RTX 4090 tables in the README are unchanged. 0.3.5 has no new speed numbers.

## 0.3.4

- Decode calls `selective_state_update` with the Mamba-2 step layout (`dt` and `D` expanded over the head dim, `A` expanded over head dim and state). A mismatch warns once. `VIESI_SSM_STRICT=1` raises instead of the PyTorch fallback.
- Decode state (conv, SSM, sliding-window ring and its scratch buffer) is allocated once and updated in place. `compile_decode` marks those buffers static before `torch.compile(..., mode="reduce-overhead")`.
- Causal conv runs the fused kernel or the PyTorch conv, not both. Later prefill chunks try FlashAttention when the queries are the suffix of the cached keys.
- Tests reset the process-global SSM backend cache. A CPU test checks that a long chunked prefill keeps a bounded cache and returns only the requested logits.
- `configs/fast_e2.yaml` is `fast_e1` with SSM state 32 (138,164,640 parameters). `fast_e1` is unchanged. No 0.3.4 speed number is claimed. The 0.3.3 RTX 4090 tables stay in the README. The design target (parity at 512–8K, at least 10× at 256K–1M) is not a measurement.

## 0.3.3

- PyTorch SSD reference matches `mamba_chunk_scan_combined`: `dA = exp(dt * A)` and the input term is `dt * x * B`, with the same dt softplus/bias clamp and `D` skip. 0.3.2 dropped `dt` on the input, so the CUDA self-check failed (max error 3.72 versus 0.0085 once `dt` is included) and `mamba_ssm` was never selected.
- Chunked prefill with an existing conv state uses a multi-token conv (`causal_conv1d_fn` with `initial_states`, or a concat of that state). The single-token `causal_conv1d_update` is only for length-1 decode. SSM state is carried with `initial_states` / `return_final_states`.
- Decode is one step: `causal_conv1d_update` + `selective_state_update` when those kernels are available, otherwise a pure-PyTorch step. The non-kernel prefill path is a vectorized chunked SSD scan.
- `decode_one_token` / `compile_decode` call that length-1 path (static token shape).
- README install line is `viesi==0.3.3` and `viesi[fast]`. 0.3.3 GPU benchmark numbers are not in this release.

## 0.3.2

- Fast inference config `configs/fast.yaml` and the same-size benchmark variant `configs/fast_e1.yaml` (about 139M). MoD, MoE, recurrent depth, the verifier, and BitLinear activation quantization are off. The mixer is a Mamba-2 SSD block.
- `ViesiModel.ssm_backend` is `mamba_ssm` or `fla` only after a one-time CUDA check against the PyTorch reference scan. Otherwise it is `pytorch`. The reference state is `(batch, heads, headdim, d_state)` and is not a `(batch, length, hidden, d_state)` tensor.
- Sliding-window attention tries `flash_attn_func(..., window_size=...)` on CUDA, then FlexAttention `BlockMask` (PyTorch 2.5+), then blocked SDPA. A static KV ring (`AttnRing`) is used when `static_kv_cache` is on.
- `prefill()` runs the prompt in chunks (default 4096) and carries SSM state plus the window cache. `num_logits_to_keep` limits the LM head (generate uses 1). `decode_one_token` is the single-token step. `generate(..., compile_decode=True)` compiles that step with `mode="reduce-overhead"`.
- Optional extra `pip install viesi[fast]` lists mamba-ssm, causal-conv1d, flash-linear-attention, and flash-attn. The base install does not depend on them.
- `benchmarks/fair_bench.py` compares `fast_e1` with a parameter-matched HF Llama (bf16, last-token logits, StaticCache, compiled and eager decode). It records whatever the machine actually measures.
- No speedup over Llama is claimed for 0.3.2. The 0.3.1 GPU run (RTX 4090, ~139M, bf16) was slower and used more memory than Llama; that is why this path exists. Re-measure with `benchmarks/fair_bench.py`.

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
