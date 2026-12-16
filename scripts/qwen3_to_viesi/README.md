# VIESI-8B long-context training

The 36-layer, 8,489,181,184-parameter layerwise student at step 19,530 took 2,646.755 seconds for a 1,048,576-token prefill and scored 0/45 across 4K, 32K and 128K. A separate step-10 E2E pilot completed a single 1M prefill in 99.64 seconds and missed the key. Step 100 scored **0/12 at 4K**, so the extension and long SFT examples below remain blocked for that checkpoint. See the [evidence and next experiment](../../docs/V039_RETRIEVAL.md). The 1M exact-match and latency gate and 8,000 aggregate training tokens/s target are still open.

## Inputs and setup

Run from the repository root on Linux with a compatible CUDA build of PyTorch 2.8 or newer. Install the project and the matching Mamba and FlashAttention kernels. Use the same shared filesystem for every node.

```bash
python -m pip install -e ".[train,dev]"
python -m pip install --no-build-isolation mamba-ssm causal-conv1d flash-attn
python -m pytest -q tests/test_long_mla.py tests/test_distill_e2e.py \
    tests/test_long_context_data.py tests/test_sequence_parallel.py tests/test_bench_niah_1m.py
```

- `runs/transplant/` contains the original `viesi_config.json`, `transplant.json` and tokenizer. The teacher defaults to Qwen/Qwen3-8B at revision `b968826d9c46dd6066d109eabc6255188de91218`.
- `runs/layerwise-2048/step_00019530/` contains the original PyTorch DCP `.metadata` and all rank shards. The stage transition reads only model tensors. A training root with a committed version-2 `resume.json` also works. The native inference GGUF cannot substitute for these training shards.
- `data/e2e.bin` and `data/long.bin` are headerless little-endian uint32 token IDs using that tokenizer. Keep datasets and config files immutable during a run. Long examples can also come from JSONL with `text`, repository-level `content`, or `problem` and `generated_solution`. Use a curated corpus of FineWeb-Edu, OpenMathInstruct-2 and clean repository code. Preserve related files in the same record. Use separate held-out documents and seeds for evaluation.

## Stage 2

```bash
torchrun --standalone --nproc-per-node=2 -m scripts.qwen3_to_viesi.distill_e2e \
  --checkpoint runs/transplant --dcp runs/layerwise-2048/step_00019530 \
  --data data/e2e.bin --output runs/e2e --seq-len 4096 --steps 1000 \
  --alpha 0.6 --temperature 1.5 --micro-batch-size 1 --grad-accum 2 \
  --logit-chunk 64 --checkpoint-every 100 --cpu-offload --stop-after 3
```

This is a three-step capacity and checkpoint probe with an illustrative 1,000-step schedule. Resume with the same options, remove `--stop-after 3` and add `--resume`. A fresh stage initializes its own AdamW state. An interrupted stage restores its sharded moments, scheduler and data cursor. The output root stores its updated model config and tokenizer alongside the DCP steps. Use `--export-final` only if rank 0 has room in host RAM for a full inference export.

The objective is `alpha * KL(teacher || student) + (1 - alpha) * CE`. KL uses temperature in [1, 2] on both distributions, with no extra temperature-squared multiplier. CE uses the next token at temperature one. The teacher is frozen. All student layers, embeddings and the untied output head are trainable. With `--alpha 0`, the vocabulary check still runs but teacher weights are skipped. With `--alpha 1`, CE is skipped. Each rank processes its own supervised tiles inside one sharded head call. Multiple tiles use activation checkpointing. A single tile retains its backward inputs to avoid recomputation, which may increase peak memory. FSDP2 defers gradient synchronization during accumulation. Use `--sync-every-microstep` to bound the memory held by unsynchronized gradients.

Stage 2 stays at 4,096 tokens. Try `--compile-student` or larger microbatches separately after measuring headroom. The teacher body compiles by default. `--no-compile-teacher` selects eager execution. `--teacher-fp8` requires Hopper and a compatible torchao installation and leaves the teacher LM head in BF16. Full-model AdamW requires more memory than the layerwise run. CPU offload trades throughput for accelerator memory. Measure peak usage before removing it. Compare steady-state `tok_per_s` against 8,000, and inspect both `checkpoint_extra_allocated_gib` and `checkpoint_extra_reserved_gib` on each save.

Stage 2 defaults to 500 steps (set `--steps 1000` for the longer schedule),
50 linear warmup steps followed by cosine decay, and an unscaled positional
path. The MLA retrieval projections start at three times the base learning
rate (6e-5 versus 2e-5). Both projection groups have 0.01 weight decay.
Embedding, normalization, bias and recurrent A_log/dt_bias/D train at 2e-5
without weight decay. Logs include pre-clip global gradient norm and the current
LR for all groups. Restart the old 10-step pilot as **model-only** transfer
(`--dcp .../step_00000010`, a new output directory); its optimizer state is
not compatible with the new schedule or dataset mix.

The default Stage-2 mix is 50% original documents, 25% passkey and 25% MQAR.
KL and CE ignore retrieval haystacks. Query tokens get unit weight and answer
tokens (including EOS) default to 8x, configurable with `--needle-loss-weight`.
The weighted objective normalizes per nonempty example before averaging across
data ranks so long document examples cannot drown short answer supervision.
This is a training signal, not a guarantee of measured recall.

Every 100 steps, after committing DCP, a fixed 12-case 4K probe runs with cached
greedy decoding. It logs three raw outputs (one per depth), targets and token
4-gram repetition. It also records seven-digit format, first-digit matches and
output diversity across all prompts. Only exact answers count. At 80%, at least 10/12
answers must be exact. This repeated diagnostic is separate from the 24-case
4K/32K holdout used to compare a final candidate. A finite loss alone does not
show that the full GPU training run updates the intended reader projections.

A 32K-or-longer context-extension launch fails before CUDA setup unless its
source checkpoint passes `--require-4k-gate 0.80`. By default it reads
`recall_gate_4k.json` from the exact committed DCP source step. Point
`--4k-gate-report` at a different copy only if it matches that source. The
validator recomputes the score and checks the step, metadata, model config,
and shard inventory. It is not a signed attestation. Long-context RoPE
(ABF/YaRN on global MLA layers 17 and 35) is enabled for extension after the
gate. Long SFT rechecks the original 4K evidence when its source is a committed
extension. Keep the original DCP, report and relative working directory available.
Restoring a stage checks the effective model config against its saved sidecar,
including settings that leave tensor shapes unchanged. The default global base
is 25,000,000, factor 32, original context 32,768.
The optional Mamba long-horizon adjustment is off by default in Stage 2.


## Context extension and SFT

The following example uses four nodes with eight GPUs each. Launch the same command on each node with its own `NODE_RANK` and common rendezvous address. All 32 ranks form one Ulysses group. The world size must divide the sequence length and both head counts. The largest supported group for this model has 32 ranks. Test each new length on the intended hardware before scheduling a long run.

```bash
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m scripts.qwen3_to_viesi.extend_context_1m \
  --checkpoint runs/e2e --dcp runs/e2e/step_00000500 --require-4k-gate 0.80 \
  --data data/long.bin --output runs/extended \
  --lengths 8192 32768 131072 524288 1048576 --steps-per-stage 200 100 60 40 20 \
  --sequence-parallel --micro-batch-size 1 --logit-chunk 128
```

These step counts illustrate the CLI. Each stage saves at its boundary. The data stream assigns 14 complete sequences to document modeling, three to multi-query associative recall and three to project/vault passkeys in each randomly ordered group of 20. Each inserted record samples its depth independently. The model sees the whole causal history across rank boundaries. Answer masks and next-token labels are shifted before sharding. The loss is normalized by the global count of supervised tokens. With `--no-sequence-parallel`, ranks process distinct examples.

Prepare real SFT JSONL with a trusted `messages` array. Each row can have a leading system message, a user question, separate `external_data` messages or a `documents` list, optional recorded tool exchanges, and an assistant answer. A row's optional `context_tokens` selects its curriculum stage. Oversized examples are skipped intact. Prompt, evidence, tool calls, observations, framing and padding receive label `-100`. Only the answer and EOS contribute to the loss. Content cannot supply its own role markers. Tool observations are external data. The loader never executes supplied code.

```json
{"documents":["R1 links to R2.","R2 specifies four units at USD 5 each."],"messages":[{"role":"user","content":"What is the total for R1?"},{"role":"assistant","thought":"Multiply units by price.","tool_call":{"tool":"python","code":"print(4*5)"}},{"role":"tool","observation":{"stdout":"20\n","stderr":"","exit_code":0}},{"role":"assistant","content":"USD 20, based on R1 and R2."}]}
```

Generate synthetic fixtures for two-document lookup, contract caps and code audits. The generator computes results from fixed Python and SymPy operations over generated integers. Use the fixtures to check the pipeline and include representative, reviewed long examples in actual training.

```bash
python -m scripts.qwen3_to_viesi.build_long_sft \
  --tokenizer runs/extended --output data/sft-fixtures.jsonl
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m scripts.qwen3_to_viesi.extend_context_1m --sft \
  --checkpoint runs/extended --dcp runs/extended --output runs/sft \
  --data data/sft-fixtures.jsonl --lengths 65536 131072 262144 524288 --steps-per-stage 20
```

## Evaluation

```bash
python -m benchmarks.bench_niah_1m --checkpoint-dir runs/sft \
  --device cuda:0 --trials 5 --chunk-size 8192 --global-kv-dtype native \
  --output outputs/niah-native.json
python -m benchmarks.bench_niah_1m --checkpoint-dir runs/sft \
  --device cuda:0 --trials 5 --chunk-size 8192 --global-kv-dtype fp8 \
  --output outputs/niah-fp8.json
```

Use `--checkpoint-dir runs/layerwise-2048/step_00019530 --config-dir runs/transplant` for the unchanged baseline. Keep seeds, decode budget and hardware fixed. Default lengths are 4K, 32K, 128K, 256K, 512K and 1,048,576 at 10%, 50% and 90% depth. Five trials give 90 cases per cache mode. The benchmark records exact seven-digit answers, timing, cached decode throughput and peak CUDA allocated/reserved memory. Review errors and OOMs alongside the scored denominator. Use `--lengths 2048 8192` for a separate allocation comparison.

Exact global attention still performs quadratic work. The 180-second 1M prefill goal, the removal of the previous 8K memory spike, sustained training speed and answer accuracy require real measurements. Passkey results alone cannot establish multi-hop reasoning or resistance to injected instructions.

For a dedicated acceptance run, use `--lengths 1048576 --depths 10 50 90 --trials 5 --require-1m-prefill-under 180`
on CUDA with a trained candidate and a separate output file. Every planned case must complete, exact-match,
and have prefill below 180 seconds; missing, failed, and OOM cells do not shrink the acceptance denominator.
Use a job-level deadline for long runs. Cached decode timing includes greedy selection and host checks,
and does not stand in for the training throughput threshold.

The observed-context section distinguishes the longest completed prefill/decode path,
the longest context with a nonempty generated answer, and the longest context at
which all planned retrieval questions exact-matched. A null maximum means there
was no qualifying observation. These are test maxima, not architectural limits.



## 4K–32K retrieval checkpoint gate

The first H100 pass used the step-10 pilot checkpoint with the transplant config's
legacy positional path (long-context RoPE **off**), and scored 0/12 exact. It did
generate at 1,048,576 tokens (99.64 seconds prefill in one case); that is not a
recall pass. The paired step-10 holdout was 0/24 with ABF/YaRN off and 0/24
with it on. Stage 2 defaults to RoPE off. Extension turns it on. Match the
positional settings of the candidate and the corresponding baseline, including
theta and YaRN settings, and keep the 12-token decode budget fixed.

For a retrieval-focused pilot, use the existing 4K document mix as filler.
The opt-in mode uses an exact 50/50 quota over each global block of 20
sequences: document modeling and direct seven-digit lookup with answer-only
labels. Train at 4K first; the mode only allows 4K, 8K and 32K. A short run is a
probe, not a guarantee that the held-out task passes.

~~~bash
torchrun --standalone --nproc-per-node=2 -m scripts.qwen3_to_viesi.extend_context_1m \
  --checkpoint runs/transplant --dcp runs/pilot/e2e/step_00000010 \
  --data data/long.bin --output runs/recall-4k \
  --retrieval-4k-32k --lengths 4096 --steps-per-stage 100 \
  --no-sequence-parallel --micro-batch-size 1 --grad-accum 2 \
  --logit-chunk 64 --cpu-offload --sync-every-microstep
~~~

The command below describes the existing step-10 control. Evaluate a frozen
candidate chosen with separate development probes under the same settings.
Use a distinct report filename and keep the holdout out of training.

~~~bash
python -m benchmarks.bench_niah_1m --checkpoint-dir runs/pilot/e2e/step_00000010 \
  --config-dir runs/transplant --device cuda:0 --long-context-rope \
  --recall-holdout-4k-32k --output outputs/recall-baseline.json
~~~

For a positional-path control, repeat the baseline with --no-long-context-rope
and a separate output. For the final candidate replace --recall-holdout-4k-32k
with --recall-gate-4k-32k.

The fixed holdout contains 24 probes: 4K and 32K, three insertion depths each,
four deterministic trials per cell, with wording and fillers distinct from
training. Each cell must score at least 3/4 exact and have all four rows measured.
Failures return nonzero after writing the report. Check general held-out
language and reasoning separately before scaling beyond 32K; this gate measures
synthetic direct recall only.
