# Implementation and optimization decisions

[Source map](#where-to-change-code) · [Answer quality](#which-optimizations-change-the-answer)
· [Measured results](#results-that-shaped-the-implementation) · [How to compare](#how-to-read-the-measurements)

## Where to change code

Trace the request from the command or endpoint to the model that owns
the state. Several models use the same HTTP ID or loader. Check the
[profile](serving.md#local-profiles) and its selected backend first.

| Change | Read first | Check |
|---|---|---|
| Command, usage or default | [Command table](../src/cli.c), [console](../src/console.c), [generation flags](../src/gateway.c), [profile parser](../src/config.c) | [Profiles](../tests/profiles.py), [terminal chat](../tests/chat.py), [context overrides](../tests/qcontext.sh) |
| Download, layout or conversion | [Pull and cache](../src/pull.c), [GGUF](../src/models/gguf.c), [SafeTensors](../src/models/safetensors.c), [quantization](../src/models/quantize.c) | [Offline pulls](../tests/pull.py), [conversion fixtures](../tests/quantize.py), [layout checks](testing.md#tinystories) |
| HTTP or routing | [Connection worker](../src/gateway.c), [pool selection](../src/route.c), [named providers](../src/providers.c) | [Provider fallback and SSE](../tests/providers.py), [worker checks](../tests/workers.sh) |
| Provider discovery and supervision | [Catalog](../tools/router/catalog.py), [policy](../tools/router/policy.py), [worker processes](../tools/router/workers.py) | [Offline validation and launch modes](serving.md#discover-or-supervise-providers) |
| Chat, JSON or decisions | [Local responses](../src/local.c), [constraints](../src/guide.c), [System One](../src/systemone.c) | [API contract](api.md), [guided replies](testing.md#tool-calls-and-json), [decisions](../tests/systemone.py) |
| Proposal, correction or replay | [Shared lookup](../src/speculative.c), [verified rows](../src/kernels/verify.chpl), [continuations](../src/train/continuation.c), then the model's decode loop | [Verification fixtures](../tests/speculative.c), [paired generation](testing.md#benchmark-generation) |
| Kernel layout, precision or scheduling | [Models](../src/models), [kernels](../src/kernels), [parallelism audit](parallelism.md), [build targets](../Makefile) | [References](testing.md#chapel-and-numerical-references), then an end-to-end run on the affected device |
| Training or calibration | [Training sources](../src/train), [activity reader](../src/models/g4profile.c), [row selection](../src/models/g4compact.c) | [Training checks](tune.md#implementation-and-checks), [candidate evaluation](gemma-specialization.md#rebuild-and-evaluate-as-activity-changes) |
| Benchmark result | [Trial runner](../src/bench.c), [clock and token accounting](../src/timing.h) | [Offline benchmark tests](../tests/bench.py), then a representative workload |

CFabric compiles C and Chapel. C owns the CLI, HTTP and file mappings.
The [kernel audit](parallelism.md) shows where C, Chapel and device code
share numerical work. See the [language plan](PLAN.md#language-choices)
for the intended split.

Use `cfllm pull`, `inspect` and `bench` for common tasks so downloads,
model loading and timing share the inference code. Python drives the optional
catalog router, test fixtures, external engines and hardware experiments.

## Which optimizations change the answer?

| Mechanism | What changes | How to compare |
|---|---|---|
| [Prefix caching](flash.md#measuring-a-prefix-hit) | A worker reuses matching prompt state. Some paths also reuse the first prediction. | Compare cold, identical and edited prompts. Record cached prompt tokens and worker count. |
| [Speculative decoding](gpu.md#automatic-speculative-decoding) | Lookup, learned continuations or an assistant propose tokens. The target checks them and supplies corrections. Batched arithmetic can affect close scores. | Hold target arithmetic fixed. Check output and committed tokens. Include rejected work and resume after a mismatch. |
| [Learning from replies](tune.md#learn-from-completed-server-replies) | A private worker can reuse previous replies. Base weights stay fixed. | Compare new arguments as well as exact repeats. A saved replay can contain private text and tool IDs. |
| [Draft vocabulary](qwen4.md#limit-dflash2-proposals) | Fewer candidates reach the verifier. Target scoring stays intact if its own vocabulary is unrestricted. | Measure accepted proposals and target passes. A cheaper draft can cost another verification pass. |
| [Target vocabulary](serving.md#limit-the-output-vocabulary), [expert routing and precision](qwen4.md#expert-routing-and-precision) | Skipped target rows, dropped experts and rounded inputs can change greedy choices. | Report changed answers, tool arguments and lengths separately. Use the same target settings on both sides of a draft comparison. |
| [Quantization](getting-started.md#convert-a-gguf-for-the-packed-cuda-path), [compaction](gemma-specialization.md) or [LoRA](tune.md) | The effective weights change. | Keep the parent available. Grade independent examples and measure full replies before promotion. |

## Results that shaped the implementation

These are separate experiments. Each row answers one question about a
particular build and workload. Follow the source for setup and limits.

| Question | Observation | Implication |
|---|---|---|
| Can more workers help Qwen4? | [Thor, Exuo, four clients](qwen4-thor.md#concurrent-request-workers) at `a94c3cd` rose from 50.00 to 60.59 aggregate tok/s with four workers instead of one. All 24 measured pairs matched. | Measure queueing and memory under load. A single user may benefit more from staying on one warm worker. |
| Does Flash lookup always help? | [GLM-4.7 on Thor](flash.md#matched-thor-measurements) rose from 41.14 to 49.49 decode tok/s for a short integer list. The sky question produced no proposals and timing ranges overlapped. | Include both predictable copy tasks and ordinary prose. Measure prompt reuse separately. |
| Is a smaller model faster? | [Gemma 4 on Thor](gemma-specialization.md#thor-experiment-december-29-2026) saved about 1 GB by requantizing, with no clear decode gain. A channel-pruned candidate passed 8/8 smoke checks at 1.19× median paired speed. The block-pruned candidate failed JSON twice. | Treat activation retention as a selection heuristic. The channel candidate also slowed down on a separate insertion-sort task. |
| When does wider verification pay? | [GPT-OSS on M1 Max](parallelism.md#baseline-metal-passes-before-expert-pairing) took 65.44 ms for four rows versus 23.25 ms for one decode step at the measured position. | Break-even was about 2.82 useful rows per pass before draft overhead. Recalculate it after kernel changes. |
| Is a smaller target vocabulary safe? | [GPT-OSS on M1 Max](rules/XP.md#profile-vocabulary-and-expert-reuse) missed 59 of 320 full-vocabulary winners with 32,768 prompt-selected rows. | Keep full scoring for a reference run. Label a reduced target as approximate. |

## How to read the measurements

For an interactive session measure time to first **visible** text and
total response time. For a saturated server divide all delivered tokens
by elapsed wall time. For kernel work record the exact shape and
precision, then confirm the result on full requests. A host wait can
overlap GPU execution. Adding both durations double counts that interval.

The Thor studies follow different revisions. Start with the
[serving measurements](qwen4-thor.md), then follow the cost you see.

| Cost | Evidence |
|---|---|
| Loading and cold faults | [Expert reads before and after listening](qwen4-thor.md#cold-starts-with-routed-experts) |
| Draft overhead | [DFlash2 and MTP](speculation-thor.md) → [layer costs](thor-layers.md) → [verification widths and waits](thor-reuse.md) |
| Routed experts and attention | [Expert reuse](thor-routing.md) · [compressed key scoring](attention-cuda-thor.md) |
| Apple GPU dispatch and waits | [Metal dispatch map](parallelism.md#apple-gpt-oss-dispatch-map) · [coding turns](parallelism.md#compare-coding-turns) |
| CPU loop order and compiler output | [Matched C, Chapel and Fab projections](cfab/bench/README.md) · [Chapel checks](chapel.md#measuring-cpu-kernels) |
| AMD hardware qualification | [Radeon tests and simulator limits](radeon.md) |

Use [the benchmark guide](testing.md#benchmark-generation) for commands.
When recording a new result include the revisions, model files, flags,
client count, warmup, sample count, answer checks and any regression.
