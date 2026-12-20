# v0.3.9 retrieval audit and experiment plan

**Decision on 16 December 2026. Keep the 4K gate closed.** The first research priority is to make the queried key select the correct distant value. The model already has a route to the early tokens. It has yet to show reliable use of that route. There is no evidence for an 8B advantage over other architectures.

## Post-tag CPU experiment with supervised Global MLA

**The 8B gate remains closed at 0/12.** A 69,078-parameter VIESI learned to
copy one seven-digit record at 4,096 byte tokens. It failed to reliably select
between two records. The [16 CPU runs](benchmarks/evidence/mla_retrieval_cpu.json)
use random initial weights, a byte vocabulary and synthetic text. None can
authorize a context extension. The historical H100 measurements below are unchanged.

### What changed

* The optional `--global-retrieval-heads 1` designates the first head of each
  Global MLA layer for content lookup. It uses the existing Q/K/V weights and
  latent cache. These heads skip rotary phases when RoPE is enabled. Other heads
  retain their configured positions. `--global-retrieval-scale` multiplies the
  designated queries after QK normalization. It defaults to 1. With RoPE off
  and gain 1, the forward computation stays the same. The extra learning signal
  is the intervention measured in the aligned variant.
* `--retrieval-weight 0.35` adds source-position cross-entropy to Stage 2.
  For a supervised token at position t, the query at t−1 must locate its
  corresponding digit or token group in the planted record. MQAR follows the
  requested key order. The formatter checks token boundaries and matching
  IDs. It rejects ambiguous splits. The auxiliary loss uses causal FP32
  scores only for annotated rows, averages over content heads and global
  layers, and normalizes by aligned tokens across data ranks per microbatch.
  This adds training work and a count reduction. Inference gets only token IDs.
* `--varied-passkeys` varies field names, record wording, questions and answer
  cues. It restricts passkey language-model supervision to the answer,
  including the initial space and EOS. The document and MQAR streams retain
  their normal supervision. This flag bundles two changes, so these results
  cannot isolate the effects of wording diversity and answer masking.
* All options are opt-in. Parameter names, optimizer grouping, cache layout,
  exact-match scoring and checkpoint gates are unchanged. A new experiment
  starts from model-only transfer. Exact resume requires the original flags
  and configuration. Extension inherits the DCP's content heads and gain.

### Results and limits

The [CPU diagnostic](../benchmarks/bench_mla_retrieval.py) uses one Mamba-2
layer with convolution width 12, then one two-head Global MLA layer. Width is
48 and latent width is 24. Each run used 500 AdamW updates, 512,000 input
tokens, FP32 and one CPU thread. The batches use seed 401 across initializations.
Training used one code per example with no other digits, no teacher and no
document or MQAR mixture. The full 36-layer training recipe remains unmeasured.

At evaluation the runner calls the existing inline probe, prefills all 4,096
tokens and generates greedily with the unchanged 12-token limit and EOS rule.
It repeats each case after replacing all seven digits, then checks the 4K
subset of the separate prompt suite. No measured test code occurred in the
corresponding training stream. The same 12 prompts recur across initializations.
Both existing suites were inspected during development, so a new blind set
is necessary for claims of generalization.

* **Short synthetic warm-up.** For seeds 11 and 29, CE alone scored 0/12
  each. Alignment at gain 1 scored 12/12 each, including changed codes, but
  only 4/12 and 11/12 on alternate wording. Gain 1.5 scored 11/12 each on
  the inline prompts and 9/12 and 8/12 on alternate wording.
* **Original Stage 2 passkey formatter.** Both baselines scored 0/12.
  Alignment alone reached 2/12 and 0/12 inline and 1/12 and 0/12 on
  alternate wording. Low training loss did not predict long-context accuracy.
* **Varied, answer-only passkeys with alignment at gain 1.** Seeds 11, 29, 73
  and 101 each scored 12/12 inline, 12/12 after changing the code, and 12/12
  on alternate wording. The matched CE-only controls at seeds 11 and 29
  scored 0/12 on all three. Both variants stored 396,864 bytes of mixer
  cache. Training throughput for those two seeds was 20,308 and 20,775
  tokens/s with alignment versus 21,445 and 18,259 without it. These shared
  CPU timings are noisy. The JSON reports prefill and cached decode separately.
  Peak process memory and GPU performance were not measured.
* **New two-receipt challenge after freezing the recipe.** Seeds 73 and 101
  scored 12/12 and 9/12 with one record and new filler. With two records,
  changing only the requested name gave **0/12 pairs correct for each seed**.
  Only one of the 48 individual answers was correct. The next bottleneck is
  binding a query to the intended record when another plausible code competes.

To reproduce the four groups locally, use the installed checkout and a CPU.

```bash
python -m benchmarks.bench_mla_retrieval --output outputs/short.json
python -m benchmarks.bench_mla_retrieval --recipe stage2-passkey --variants baseline aligned --output outputs/original.json
python -m benchmarks.bench_mla_retrieval --recipe varied-passkey --variants aligned baseline --output outputs/varied.json
python -m benchmarks.bench_mla_retrieval --recipe varied-passkey --variants aligned --seeds 73 101 --challenge --output outputs/receipts.json
```

## Two competing records at 4K

The [matched CPU experiment](benchmarks/evidence/mla_binding_cpu.json)
separates an inference change from additional training. Both seeds (73, 101)
start with the 500-step varied, aligned recipe above. The two arms copy the
same weights within a seed, reset AdamW at 0.0005 and train another 200
updates of 8 × 128 byte tokens, for 716,800 input tokens total per arm.
One arm continues single-record training. The other uses four single-record
examples and two pairs per batch. Within each pair, both records stay fixed
and only the requested name and answer change. These simplified CPU runs
exclude document and MQAR training.

In Stage 2 the separate opt-in `--paired-passkeys` instead uses two of the
five passkey slots per 20 examples. A group seed recreates the same synthetic
background, record order and positions even when different ranks process the
two questions. Each slot consumes one input block. The remaining three
passkeys, five MQAR examples and ten documents keep their existing settings.
The CLI replay test saves between the two questions and checks the restored
model, optimizer, labels, weights and source positions against continuous training.

### The inference change

On a CPU model trained with retrieval heads, call
`model.eval().configure_ngram_memory(gain=5, order=4, window=36, min_matches=1)`
before a fresh prefill under `torch.inference_mode()`. The experimental
reader compares token IDs exactly. When a four-token sequence has occurred
exactly once before, it links to the continuation of that earlier occurrence.
For the next 36 query positions, the last Global MLA layer can add 5 to the
attention scores of its content heads over the corresponding 36-token
continuation. Each key receives the gain at most once, and the causal mask
still excludes future positions. At higher `min_matches`, several distinct
sequences must support the same key. The reader receives no labels, name
list or digit parser. It never writes answer tokens. A third occurrence
cannot change an earlier link.

This runtime option defaults to off, does not persist in weights or DCP and
requires a fresh cache after changes. Disable with
`model.configure_ngram_memory()`. Chunk-wide MoD routing is excluded. For a
dense, terminal Global MLA layer, only requested suffix queries need scores,
while all earlier latents still enter the cache. Other layouts compute all
queries. The CPU path uses bounded attention tiles. Full prefill builds a
sorted index of the prefix. Single-token decode reuses the last 35 links
and searches only for the new sequence, with work linear in prefix length.

### What the controls show

The [first two-record suite](../benchmarks/mla_binding_cases.py) fixes
12 contexts at depths 10%, 50% and 90%. Each case has a single-record
control, questions for A and B, and the same two questions after swapping
the codes. A strict success requires **all four** two-record answers to be
exact. Half the pairs share a two-digit prefix. Both assignments, positions,
names and the entire prompt digest are regression tested.

* With single-record training, switching the reader on at one match changed
  strict success from 0/12 to **10/12 and 9/12**. Both seeds answered 44/48
  individual two-record questions correctly. Original assignments alone
  scored 10/12 and 11/12. The earlier two-receipt challenge reached 12/12
  and 6/12 pairs. Both seeds kept 12/12 on the inline, changed-code and
  alternative-wording single-record tests.
* Paired training by itself gave 0/12 strict at both seeds and reduced inline
  accuracy to 9/12 each. With the reader it gave 10/12 and 5/12 strict.
  This evidence favors testing the reader without paired fine-tuning first.
* Persistent mixer cache grew from 396,864 to 429,912 bytes at 4K. The extra
  33,048 bytes are 4,096 int64 token IDs plus 35 int64 links. This excludes
  temporary index and attention workspace. On the single-record training
  arm, median cached steps increased from 7.04 to 8.09 ms and 5.89 to 6.85 ms.
  Prefill timings also reflect suffix pruning and a different attention
  kernel. Shared CPU load varied, so the runs cannot isolate a speedup.
  No GPU or peak process memory conclusion follows.

### Independent check after changing the match threshold

In the first suite a single incidental four-byte sequence ending in a newline
could give a competing record the same bonus as several matches on the
queried name. We kept the same gain, order and window and required two
distinct matches. The first suite then became development data. The
[new confirmation prompts](../benchmarks/mla_binding_confirmation.py) were
frozen before running this comparison. They use 24 different names of five
to eight bytes, six new template pairs, different filler and 24 new codes.
Half the pairs share two or three initial digits.

The [confirmation measurements](benchmarks/evidence/mla_binding_confirmation_cpu.json)
use the single-record training arm at seeds 73 and 101. For each seed the same
weights were evaluated three ways. With the reader off, neither seed passed
any strict case. Requiring one match gave 11/12 and 10/12. Requiring two gave
**12/12 and 10/12**, with 48/48 and 45/48 individual questions correct.
On the first suite, two matches gave 12/12 and 11/12. Inline, changed-code
and alternate-wording single-record recall stayed at 12/12 for each seed.
The earlier two-receipt challenge still gave 12/12 and 6/12. No tested
answer value was present in the corresponding synthetic training stream.

These two seeds reuse the same prompts. The small diagnostic rewards exact
lexical repetition within a short distance of the value and query. It does
not establish semantic retrieval, performance with a subword tokenizer,
or 8B accuracy. The original gate and its evaluation inputs are unchanged.

Reproduce the two comparisons from an installed checkout. Both commands
train the small model from scratch on CPU and write aggregate metrics.

```bash
python -m benchmarks.bench_mla_binding --output outputs/binding.json
python -m benchmarks.bench_mla_binding --confirm --output outputs/confirmation.json
```

## Four competing records from 4K to 32K

The [length sweep](benchmarks/evidence/mla_scaling_cpu.json) keeps the
single-record training arm, two-match reader and seeds 73 and 101 fixed.
Each [harbour register](../benchmarks/mla_four_records.py) holds four
different names and codes. Only the requested name changes between its four
questions. A register passes if **all four answers** are exact. Across
4,096, 8,192, 16,384 and 32,768 bytes, each register keeps the same facts
and record order. Three records stay at matched fractional depths and the
last stays 180 to 380 bytes from the question. These are 12 registers
reused across lengths and seeds. Half contain two codes with a common
three-digit prefix. None of the measured values appeared in training.

* Both seeds answered all 12 single-record questions at each length.
  Seed 73 also passed all 12 four-record groups at every length.
  Seed 101 passed **only 1/12 groups at each length**. Its individual
  scores were 20, 18, 15 and 17 out of 48, in increasing length order.
  Even the nearest record scored only 3, 4, 3 and 3 out of 12.
* With 8,192-token prefill chunks, the last two predictions agreed in
  argmax with a 997-token chunk schedule followed by cached decode on
  one midpoint prompt per seed and length. The largest absolute logit
  difference was below 0.000047. This checks one path through each cache.
* Persistent mixer cache grew from 429,912 bytes at 4K to 3,411,800 at
  32K. At 32K, median prefill took 1,027 and 912 ms, and each cached step
  took 34.2 and 41.3 ms, respectively. These are one-thread FP32 runs
  sharing a CPU. Timings exclude training, and cache storage excludes
  temporary allocations. Neither the memory nor the timings extrapolate
  to the 8B model.

```bash
python -m benchmarks.bench_mla_scaling --output outputs/scaling.json
```

### Keeping the source position in order

The [first-error diagnostic](../benchmarks/mla_error_trace.py) replays
the model's generated prefix up to the first wrong digit. It checks that
the replay predicts the same next token as the cached model, then locates
the maximum score of the content head. At 4K, seed 101 missed 28 of 48
harbour questions. In **21 of those 28 misses**, the peak was inside the
right code at the wrong digit. Four peaks were in competing records and
three were on the correct digit. A peak alone cannot establish causation.
Doubling the gain on the whole region to 10 still gave just 1/12 groups.

The opt-in CPU reader now supports
`model.eval().configure_ngram_memory(gain=5, order=4, window=36, min_matches=2, continuation_gain=6)`.
For a query at position q, a supported key k gets another 6 score units
when the two tokens at q−1 and q match those at k−2 and k−1. This favors
the next position in a repeated sequence. The calculation uses the same
causal token history across page boundaries, without access to target
values. The extra gain defaults to zero. It adds tile comparisons and no
persistent state. Changing it requires a fresh cache. Training, DCP state
and the scoring rules are unchanged.

The [continuation measurements](benchmarks/evidence/mla_continuation_cpu.json)
use the same tiny model and training budget. The harbour set became
development data when we examined its failures. With the extra gain,
seed 73 still passed all 12 groups at each length. Seed 101 passed
**10, 9, 8 and 9 groups** at 4K, 8K, 16K and 32K, respectively. Its
individual scores were 46, 44, 43 and 44 out of 48. Both seeds retained
12/12 single-record recall at every length. All eight midpoint cache
checks agreed in argmax, with maximum absolute logit error below 0.000048.

For an independent 4K check, the [theatre registers](../benchmarks/mla_four_confirmation.py)
were frozen before scoring. They contain 48 new names and values with
different filler, templates and positions. Each trained model saw the
same questions with and without the continuation gain. Seed 73 stayed
at 11/12 groups and 47/48 individual answers. Seed 101 moved from 5/12
to **11/12 groups** and from 38/48 to **47/48 individual answers**.
With the gain enabled, both seeds passed all 12 inline, changed-value,
two-receipt and two-record confirmation cases. None of these synthetic
checks can authorize extending a production checkpoint.

A third initialization (seed 2026) ran at 4K only, after fixing the
configuration. It reused the same prompts as the other two seeds.
On the theatre registers it went from 8/12 to **10/12 groups** and
42/48 to 46/48 individual answers. With continuation enabled it passed
all 12 harbour groups, all 12 two-record confirmation groups and all
inline, changed-value and alternate-wording single-record checks. No
tested answer occurred in any of the three synthetic training streams.

The [interleaved timing and trace](benchmarks/evidence/mla_error_trace_cpu.json)
for seed 101 show one remaining shifted peak and one incorrect prediction
despite a correct peak on the harbour set. After warm-up, the runner
alternated modes on the same 12 prompts and reversed their order on a
second pass. Across 24 prefills and 168 cached steps per mode, median
prefill rose from 86.93 to 92.66 ms (+6.6%) and cached steps rose from
6.18 to 7.03 ms (+13.8%). Both stored 429,912 bytes of persistent mixer
cache. The fixed-order confirmation timings vary more with shared CPU
load. This is an observed cost on one host. Peak memory was not measured.

Token-level repetition is a strong assumption. An exact two-token suffix
can occur more than once or reinforce an earlier mistake. A name may
also occupy fewer than four tokens with a subword tokenizer. Before
expanding the experiment, test overlapping names, ambiguous continuations
and a held-out tokenizer under the same paired controls. Require at least
10/12 strict groups per seed at each tested length and track latency
separately. This research target leaves the original 8B gate unchanged.

```bash
python -m benchmarks.bench_mla_scaling --continuation --output outputs/continuation.json
python -m benchmarks.bench_mla_scaling --continuation --seeds 2026 --lengths 4096 --output outputs/new_seed.json
python -m benchmarks.mla_error_trace --seed 101 --output outputs/error_trace.json
```

### Reducing reader overhead on CPU

The [paired CPU timings](benchmarks/evidence/mla_reader_cost_cpu.json)
compare the reader in commit `a5056f0` with three changes. A dense terminal
Global MLA projects only requested output rows and runs its feed-forward
network on that suffix. All latent keys and values remain available.
Bounded integer n-grams use a single stable sort when they fit losslessly
in a signed 64-bit key, with a lexicographic fallback. For one query,
small batches and short windows, the reader intersects supported spans
before comparing local token pairs.

Both implementations used the same seed-101 weights, one CPU thread and
the two-match byte reader with continuation gain 6. Each length used
12 harbour questions twice in opposite orders after warm-up. All greedy
outputs agreed, including one incorrect answer at each length. The largest
logit difference on the two warm-up suffix checks was below 0.000001.
At 4K the median prefill fell from 62.49 to 57.59 ms and the median
cached step from 4.43 to 4.28 ms. At 32K those times went from 550.45
to 468.56 ms and 21.68 to 19.68 ms. Persistent cache sizes were identical.
These timings cover one shared CPU and the existing byte reader only.
The 12 selected questions per length do not constitute the four-query
group test.

To repeat, supply a trusted checkout of the reference commit. The command
imports Python source from its `src` directory.

```bash
python -m benchmarks.bench_mla_reader_cost --reference-src ../reference/src --output outputs/reader-cost.json
```

## 4K retrieval with Qwen3 segmentation on CPU

**The 8B checkpoint still has 0/12 measured inline.** The [subword
experiment](benchmarks/evidence/mla_subword_cpu.json) trains a new
142,710-parameter model on one CPU thread in FP32. It uses the
[Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/tokenizer.json)
from the teacher revision. The runner checks its SHA-256 and never
downloads weights or emits checkpoint gate evidence.

To keep the model small, the runner assigns each native ID encountered
one distinct row in a fixed 1,024-row vocabulary. Training uses 119 IDs.
New input IDs get unused rows only after training, for 549 IDs in total.
All output rows compete at each step. An unmapped winner counts as a
miss. The two-layer model receives 716,800 training tokens over the same
500 + 200 single-record updates. Training filler samples individual
character tokens. The fixed inline probe still concatenates encoded
segments. Every four-record prompt round-trips through the tokenizer at
exactly 4,096 tokens. No test code appeared in synthetic training.

### What changed

The [theatre and one-letter contrast sets](../benchmarks/mla_subword_cases.py)
became development data. Before generation, the four-token reader requiring
two matches gave the first digit of the requested code a bonus on **0/96**
questions. Looking for a single token with exactly one prior occurrence
gave it a bonus on **96/96**, without boosting the first digit of any
rival. That measures where attention can look. The model still has to
generate seven correct digits and stop.

An optional output bias now uses the attention distribution from the last
Global MLA reader. For each content head, normalize over **all** causal
keys across pages. Keep the mass on keys supported by the reader, average
it over content heads and sum it by source token ID. Add this mass times
`copy_gain` to the normal language model logits. The reader receives no
target, answer length or digit mask. Unsupported positions contribute
nothing. Greedy decoding, EOS handling and the 12-token budget stay fixed.
The new gain defaults to zero. Start a fresh cache after changing it.
It adds temporary work and stores no new model or optimizer tensors.

### Paired results and limits

Within each seed, all four modes use identical weights and prompts. The
[library holdout](../benchmarks/mla_subword_holdout.py) was frozen before
scoring and has new names, values, filler and templates. Half of the
registers use names separated by one letter. Only the requested name
changes within each register. One group passes when all four answers
match. Counts below follow seeds 73, 101 and 2026, each out of 12.

* The original four-token settings gave 0, 2 and 2 on inline prompts
  and zero complete library groups for each seed.
* Unigram matching with region and continuation gains of 5 and 6 gave
  12/12 inline at every seed and 6, 9 and 12 library groups. Increasing
  those gains to 8 and 12 gave 10, 9 and 12 groups.
* Adding an output gain of 8 to the stronger reader gave **10, 12 and
  11 library groups**, or 46, 48 and 47 individual answers out of 48.
  Seed 101 stopped one digit early on three library questions before
  this change and on none afterwards. **Seed 2026 lost one group**.
  The gain therefore stays opt-in. Inline remained 12/12 on all three.
  The theatre set gave 11, 11 and 12 groups and the one-letter set gave
  11, 10 and 12.

The three seeds reuse the same questions. On the library set the stronger
reader alone took 61–66 ms median prefill and 5.22–5.47 ms per cached
step across seeds. With the output bias those medians were 78–81 ms and
6.50–7.25 ms. Modes ran in fixed order on a shared CPU. These observations
include load variation. Both paths stored 429,912 bytes of mixer cache,
excluding workspaces. The speed comparison in the preceding section
used the byte model without the output bias.

Next, test the frozen settings with repeated occurrences of the same name,
queries that require abstention, and variable-length values. Track false
copies and early stops alongside exact match. The experiment does not
establish general recall, performance with the full 8B output vocabulary,
or reliable subword retrieval beyond 4K.

To reproduce locally with a trusted copy of the pinned tokenizer, use
the training dependencies and run the following command.

```bash
python -m benchmarks.bench_mla_subword --tokenizer /path/to/tokenizer.json --compare-copy --seeds 73 101 2026 --output outputs/subword.json
```

Set `VIESI_QWEN_TOKENIZER` to that file for the offline integration tests.

## What the H100 reports establish

The [aggregate and six original SHA-256 hashes](benchmarks/evidence/v039_h100_pilots.json) separate the pilots from the [layerwise step 19,530 GGUF](VIESI_8B_MODEL_CARD.md). No GPU measurement was taken after these code changes.

* **Step 100.** The two-H100 run processed 1,638,400 tokens in 100 steps. The recorded median over steps 11–100 was 546.13 aggregate tokens/s. Peak allocation was 33.06 GiB per GPU. The summary contains sampled steps and a recorded median, so the full distribution cannot be reconstructed. The final KL + CE was 1.0682. There was no held-out loss measurement.
* **Step 100 recall.** All 12 answers had seven digits, six had the right first digit, and none had all seven. Eight responses were `7999444`. Five different strings occurred across 12 distinct targets. Within-answer repetition can be zero while a model gives the same answer to different questions. Only 4,096 tokens were probed. The longest runnable input and recall above 4K are unknown.
* **Step 10.** Nine short and three extended cases gave 0/12 exact. One H100 with BF16, native latent cache, RoPE off and 8,192-token chunks completed a 1,048,576-token prompt at 50% depth. Prefill took 99.64 s at 42.50 GiB peak allocated. It generated 12 tokens, with 4.51 tokens/s over the 11 subsequent cached steps. The single 1M answer was wrong. The separate paired 4K/32K holdout scored 0/24 with ABF/YaRN off and 0/24 on. The floor result cannot distinguish the two positional paths.

The inline prompt, holdout wording, checkpoint and training schedule differ between pilots. No before/after improvement can be inferred. The earlier 2,646.755 s layerwise 1M prefill is also a different measurement. A maintainer with the original reports can run `python -m benchmarks.summarize_v039` from the repository root. It checks the planned rows, raw exact matches, paired identities and step summaries before emitting aggregates. The published aggregate cannot authorize extension.

## How an early digit reaches a prediction

1. At each Mamba-2 layer, a causal convolution feeds a gated selective scan. An early write enters a head's state through its input-dependent B and step size. Each intervening update attenuates that contribution by a factor of `exp(-softplus(A_log) * dt)`. C reads a mixture of past writes. The residual carries information at the current position. A slow decay can retain a signal while many records interfere with one another.
2. Local MLA at zero-based layers 8 and 26 attends to the current position and 511 predecessors. A distant token outside the ring can only influence this query through features already propagated by earlier layers. Chunked prefill masks unfilled history, and a resumed ring uses its accumulated offset.
3. Global MLA at layers 17 and 35 can revisit every earlier token. A fused projection produces Q and a shared 512-wide latent per position. K and V are reconstructed from that same latent. Q/K normalization and optional rotary phases precede causal attention. The output projection writes the weighted values back into the residual. The last MLP, final RMSNorm and untied vocabulary head then predict the next digit. The paged implementation merges prefix and diagonal blocks using log-sum-exp. The latent cache grows linearly and exact global prefill still requires quadratic attention work.
4. Stage 2 defaults to the original path without RoPE. Order then reaches the reader indirectly through preceding causal mixers. The optional extension path applies local rotary phases and global ABF/YaRN. Enabling scaling only at evaluation cannot demonstrate the effect of training with positions.

**Leading hypothesis.** Two global readers must select a record and preserve its digit order after a shared low-rank K/V projection. This is the most direct place to investigate key binding. Too few examples, weak teacher predictions, an answer-format shortcut and compression are competing explanations. With the default 50/25/25 mix, a 400-example run has just 100 direct passkeys and 100 multi-query examples. Upweighting answer positions amplifies both KL and CE. The original teacher's digit probabilities, attention patterns and trained tensors were unavailable. No individual cause has been established.

## What was reproduced locally

* A tiny hybrid matched full causal evaluation through chunk boundaries, partially filled and wrapped rings, resumed prefill and cached decoding with RoPE off and on. Tests isolate the sliding mask and rotary phases around 4K, 32K and 1M. Coordinate tests do not run a million-token model.
* Requesting seven suffix logits from a 17-token prompt in chunks of five returned just two. The fixed prefill collects the overlapping rows. A dynamic window retained a 10,560-byte projection for a 320-byte tail. The cache now owns the required slice. The step-100 probe requests one logit and uses static windows.
* An impulse with a 0.001 step size stayed at 1.0 in a fresh BF16 single-token reference cache after 128 decays. FP32 state now agrees with the chunk scan at about 0.9151. Width-one convolution no longer retains a history. Kernel selection uses a private RNG. These are edge-case and reproducibility fixes with no demonstrated effect on pilot accuracy.
* The [first-digit regression](../tests/test_needle_learning.py) shifts labels and weights once. Supervision on one digit reached all seven record positions, both halves of Q/latent, the K/V up-projections and the output projection on both MLA paths. Future answer tokens received zero gradient. With CE only, the tiny model went from 0/2 to 2/2 on two fixed training examples after 60 updates, including cached greedy continuation and EOS. This demonstrates memorization.
* With inert filler and default seed 42, the first 400 mixed examples contained no synthetic question or planted value from the 12 inline or 24 held-out cases. The original external corpus could not be checked. Inline and holdout prompts share a filler bank and differ in questions, records and seeds. Stage 2 predicts the space after `Answer:`, while inline v1 already supplies it. Keep the protocols fixed and test prompt sensitivity on separate development examples.
* In a two-rank CPU FSDP test with four tiles on one rank, the other needed one head tile for two labels or an empty shard. It now runs that tile once, with dense-reference loss and gradient parity. No padding to the busiest rank or backward replay of a single tile is needed. Retaining a single tile can raise peak activation memory. Dense documents still require tiled vocabulary projections, and the slowest rank still limits throughput.
* Weighted CLI replay matched inputs, labels, weights, model, AdamW moments and groups exactly on CPU for mixed and CE-only objectives. Changed cursor, objective, group metadata, model configuration and incompatible AdamW shapes or dtypes fail closed. Model-only transfer starts a fresh optimizer. The 36-layer layout retains 431 state tensors. Production DCP recovery and fused CUDA paths have not been revalidated.

## Matched CPU controls

Run `python -m benchmarks.bench_retrieval_controls --output outputs/controls.json` with the project installed. [Per-seed results](benchmarks/evidence/v039_cpu_controls.json) use one CPU thread, FP32, four layers, width 24, four heads, 24,840 trainable parameters and 122,880 training input tokens per run. The same batches and AdamW schedule were used for each variant within each seed. Feed-forward widths of 48, 49 and 56 compensate for MHA, Mamba-2 and MLA parameter costs. This matches size while changing how capacity is allocated. These are small implementations trained from scratch.

Each prompt has four distinct key/value pairs, filler and a query. Score a single token from the full vocabulary. A second prompt swaps the requested value with another record. A third changes only the queried key. A fixed-slot copier can average 25% on original prompts and can even pass both value-swap cases by chance. It cannot answer all three correctly. Each length uses the same 128 held-out examples across seeds 11 and 29. Counts in each pair below are per seed, each out of 128.

| Mixer | Original 48 | Original 96 | All three 48 | All three 96 | Training tokens/s | 96-token cache bytes |
| --- | --- | --- | --- | --- | --- | --- |
| Full causal Transformer | 30 / 23 | 14 / 16 | 1 / 0 | 0 / 0 | 18,426 / 19,485 | 73,728 |
| Mamba-2 only | 32 / 21 | 29 / 18 | 4 / 0 | 1 / 0 | 11,799 / 11,953 | 3,456 |
| Alternating Mamba-2 and full MHA | 22 / 24 | 20 / 19 | 0 / 0 | 0 / 0 | 13,785 / 14,997 | 38,592 |
| VIESI, local and global MLA | 17 / 40 | 17 / 33 | 0 / 0 | 0 / 0 | 15,258 / 15,197 | 6,412 |
| VIESI, rotary base 1M and factor 1 | 18 / 31 | 17 / 27 | 0 / 0 | 0 / 0 | 14,144 / 14,113 | 6,412 |

Neither VIESI variant changed its prediction on any of the value swaps. No family reliably bound the queried key to the value at this budget. The Transformer trained faster here and stored more cache. Mamba-2 used the smallest cache. These controls do not rank trained 8B models or test seven-digit generation.

Training rate uses median step time after five warm-up steps, excluding data creation. At length 96, unscaled VIESI's batch-one median prefill was 5.814 / 5.785 ms and a single cached step took 3.263 / 3.183 ms. The full Transformer measured 6.181 / 4.925 ms and 4.355 / 3.332 ms respectively. Ten timed calls follow one warm-up. Timings on a shared CPU are noisy. Cache bytes count persistent mixer tensors after prefill. The JSON separately records AdamW tensor bytes, excluding activations. Peak process memory and sustained decode remain unmeasured.

## Ranked experiments and milestones

1. **Test answer dependence first.** Keep the architecture fixed and measure the teacher's probability of the correct digit, student digit margins and free-running exact matches on development-only key swaps. Compare the current mix with CE-only retrieval supervision while retaining document KL in a separate opt-in experiment. This targets a possible conflicting teacher signal with low implementation risk, unchanged cache size and potentially less teacher work. Reject it if held-out language quality or key dependence regresses. The existing `--alpha 0` control disables KL for all examples.
2. **Isolate the two global readers.** On development examples, ablate each reader's contribution to the answer and compare record attention mass with equal-length distractor spans. Test unscaled rotary training in a separate arm using `--long-context-rope --global-rope-theta 1000000 --yarn-factor 1`. This adds phase computation without widening the cache. A scaled diagnostic cannot satisfy the original no-RoPE gate. If order sensitivity remains poor, try an opt-in wider global latent or separate K/V projections only after measuring reconstruction and selection errors. Wider latents increase cache bytes and change weight shapes. Use a new transplant and optimizer for that arm.
3. **Defer more global layers and slower SSM heads.** Extra readers add quadratic prefill work and linear cache storage. Slower heads preserve state size but can increase interference. Both require controlled gains over the existing configuration. Keep default behavior and strict loading unchanged.

The next GPU comparison requires separate authorization. Start from the same frozen source DCP with a fresh optimizer for each arm, identical tokenizer, corpus order, seed, precision, kernels and two-H100 topology. Use 100 steps of four 4,096-token examples, the same LR horizon, and compare uninterrupted and resumed training. Measure at least two seeds. Report median throughput over steps 11–100, peak allocated and reserved GiB per GPU, checkpoint overhead, held-out CE and task accuracy separately. Compare against a concurrent unchanged control. Investigate any reproducible slowdown, memory increase, logit mismatch or quality regression before promotion. The historical 546.13 tokens/s is a reference, not a matched control for new code.

* **4K first.** Require at least 10/12 exact on the fixed unscaled inline probe. The gate binds raw scores to the specific saved step, config, metadata and shard inventory. Never lower the threshold or shorten the 12-token budget to pass.
* **Freeze before holdout.** Require all 24 cases measured and at least 3/4 exact in each 4K/32K × 10/50/90% cell with the specified native cache and positional settings. Check independent unseen documents, new key swaps and held-out language quality before expanding. Treat the repeated inline probe as a development set.
* **Scale only after the gates.** Track longest completed prompt, nonempty output, all-exact length, prefill latency, sustained decode throughput and peak inference memory independently. The eventual 1M target requires all 15 planned trials exact and each prefill below 180 s. For a backbone comparison, repeat the Transformer, SSM and hybrid arms near 8.49B parameters with matched trainable and active counts, initialization budget, training tokens, precision, hardware, tokenizer, kernels and evaluation grid. Report confidence intervals, failures and trade-offs. These milestones remain unverified.
