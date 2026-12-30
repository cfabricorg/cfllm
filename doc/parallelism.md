# Inference waits and parallelism

Scope covers the CFLLM server, local model paths, Chapel sources, Metal
and CUDA launches, and the CFabric lowering used to build them. A remote
provider is observable up to the socket boundary. Its scheduler and kernels
need a provider trace. The Core ML probe is a separate experiment.

| Investigating | Start here |
|---|---|
| Client or worker latency | [Measurement method](#how-to-measure) · [Request path](#request-path-and-waits-shared-by-multiple-kernels) · [Coding turns](#compare-coding-turns) |
| Apple GPU | [Measured priorities](#where-to-look-first) · [GPT-OSS dispatch map](#apple-gpt-oss-dispatch-map) |
| CUDA and HIP | [Shared projections](#shared-cuda-and-hip-projections) · [Radeon](#radeon-hip-projections) · [Inkling](#inkling-cuda-projections) · [Qwen4](#qwen4-and-cuda) · [Gemma 4](#gemma-4-cuda) · [Flash](#flash-gguf) |
| CPU and training | [Placement](#cpu-compiler-and-placement) · [Qwen3 reference](#qwen3-cpu-reference) · [Dense rows](#dense-cpu-rows) · [LoRA](#cpu-adapter-training) · [Attention gradients](#backpropagation-for-attention-adapters) |

When changing kernel coverage, run `python3 tests/check-parallelism.py`
and the relevant [numerical tests](testing.md#chapel-and-numerical-references).

## CPU adapter training

The host lends disjoint FP32 spans to the synchronous
[Chapel kernels](../src/train/lora.chpl) for one call. `cf_lora_add` computes
the rank vector before independent vocabulary rows add their update.
`cf_softmax_grad` saves the target margin before replacing logits with loss
gradients. The maximum and mass reductions precede normalization.
Sum FP32 exponentials in FP64, then round the denominator once. A
151,936-way regression with one peak and all remaining logits at -17
relative to that peak catches loss of the whole tail in an FP32 sum.
`cf_lora_backward` accumulates into separate A and B rows in sample order.
At rank eight, `cf_lora_dz8` reduces each token's logit gradients in
vocabulary order. Once every rank gradient is ready, `cf_lora_batch8`
partitions A by column and B by row while preserving sample order.
Complete the batch and reduce its norm before `cf_adamw` updates parameters
and FP32 moments independently. No gradient buffer is shared between workers.
The [scalar check](../tests/lora.c) uses odd dimensions and compares both
factors with finite differences of an independent double-precision loss.

For Qwen3, score complete target rows independently. Compare one and
several lanes, including ranks with fewer columns than workers. Training
on the same backend should produce identical checkpoints.

## Where to look first

On the Apple M1 Max the largest measured opportunity was **expert
projection**, especially for prompt processing. The CPU often sits blocked
during the command because the GPU is busy. Removing the host wait alone
cannot remove that GPU work.

| Priority | Candidate | Evidence and decision |
|---|---|---|
| 1 | Reuse MXFP4 work across rows that actually share an expert | Gate/up and down together accounted for 73.69% of sampled prefill stages and 47.71% of decode. Doubling both models **1.58× prefill** and **1.29× decode** for these shapes. Measure active expert overlap, bytes and unpack instructions first. [Interleaving alone](rules/XP.md#check-expert-scheduling-on-real-token-sequences) did not establish a chat gain. |
| 2 | Avoid unproductive verification | Four-row verification cost 65.44 ms against 23.25 ms for decode. Require more than 2.82 useful rows on average before draft overhead. Fit thresholds by width, context and prompt class. Test disabling drafts after low acceptance against serial greedy IDs. |
| 3 | Improve dense Chapel projection and full head | At decode, doubling QKV plus output models 1.15×. Doubling the entire vocabulary stage models 1.08×. Both include memory and math. Check bandwidth and occupancy before choosing wider vectors. |
| 4 | Skip unnecessary prefix work and isolate serving state | [Edited lookup](rules/XP.md#batch-local-attention-after-the-first-window) avoided 192 prompt tokens. Check hit rate and idle preparation cost in multi-turn use. Independent sequences offer throughput even when one token is sequential. |
| 5 | Reduce Qwen4 host round trips on Thor | Profile HC residual additions, index selection and routed expert binding at current HEAD. Use the archived trace as a lead. Require a new GPU timeline before predicting speedup. |

Do not extrapolate the attention share at 516 preceding tokens to a 65K
chat. The KV scan grows, and the index path on Qwen4 changes placement.
A saturated GPU and an idle CPU are compatible. Distinguish compute,
memory, scheduling and lack of useful work with device counters before
calling an individual dispatch bandwidth-bound.

## Baseline Metal passes before expert pairing

M1 Max, 32 GiB, GPT-OSS 20B GGUF, full vocabulary, 1,024 context,
CFabric `394e7df59`. Three processes, five samples per mode per process.
The workload tokenizes an 80-service lookup and advances through actual
states. It uses fixed input IDs at each position to isolate execution
cost, without sampling or network time. The five modes at position 256
rotate order. Counts cover all layers. Times are independent medians in
milliseconds, including outliers in the underlying CSV.

| Mode | Position | Rows / predictions | Dispatches | Wall | CPU waiting | GPU | Outside GPU | Split GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short decode | 64 | 1 / 1 | 195 | 18.56 | 18.43 | 17.95 | 0.58 | 23.21 |
| Interior prefill | 256 | 4 / 0 | 288 | 57.94 | 57.78 | 57.40 | 0.68 | 60.80 |
| Decode | 256 | 1 / 1 | 207 | 23.25 | 23.09 | 21.09 | 0.60 | 24.74 |
| Verify two | 256 | 2 / 2 | 255 | 33.73 | 33.54 | 33.08 | 0.68 | 37.67 |
| Verify three | 256 | 3 / 3 | 291 | 47.93 | 47.61 | 47.22 | 0.60 | 52.92 |
| Verify four | 256 | 4 / 4 | 291 | 65.44 | 65.22 | 64.70 | 0.67 | 66.87 |
| Longer decode | 516 | 1 / 1 | 207 | 19.16 | 19.02 | 17.42 | 0.63 | 23.35 |

The small configured context allocates eight global attention partials.
Position 256 needs three chunks per query, so only two rows fit at once.
This adds 36 dispatches at widths three and four compared with width
two. Test scratch capacity separately from context length. Position 516
switches to eight query heads per group. Timings varied across processes,
so a lower median there does not establish that more context is faster.

For verification, let useful rows include the anchor's prediction and
each additional valid prediction through the correction or bonus. Compare
`(draft_ms + verify_ms) / mean_useful_rows` with `decode_ms`. Ratios of
the medians give rough break-even estimates of 1.45, 2.06 and 2.82 useful
rows for widths two, three and four before drafting. These are costs,
not observed acceptance. Benchmark real outputs before enabling a policy.

## Compare coding turns

On a Mac with the GPT-OSS weights linked and the local Ollama daemon
running, leave both engines unloaded. From the repository root run

```sh
make cfllm
python3 tools/bench-gpt-decode.py --rounds 2 >build/coding.jsonl
```

Each round starts a fresh local CFLLM server with drafting disabled,
then one with adaptive drafting, then loads Ollama. Alternate rounds
reverse that order. The script warms each engine before timing and
releases it afterwards. It uses a 65,536-token context, greedy direct
answers, 12 coding turns and a 192-token cap. Use `--turns` and
`--tokens` for shorter checks. The first greedy run supplies the
assistant history for every engine. Ollama receives raw Harmony text.
CFLLM replies must match exactly and completion replay fails the run.
Check `match` and `finish` before comparing timings. Different output
lengths can dominate wall time and the engines count decode differently.

To include reasoning and measure latency to the first visible answer, run

```sh
python3 tools/bench-gpt-decode.py --effort medium --turns 4 --tokens 2048 >build/reasoning.jsonl
```

With `--effort low`, `medium` or `high`, the benchmark streams from
CFLLM's chat endpoint and Ollama's native chat endpoint. Both receive
the same message history and effort setting. Each engine renders its own
chat template. The default generation cap in these modes is 1,536 tokens.
`first_s` starts before the HTTP request and ends at the first nonblank
answer text. Role headers and reasoning chunks do not count. The client
reports CFLLM's reasoning token count and keeps only visible replies in
the conversation history. It fails on incomplete streams or missing
answers. Run `python3 tests/bench-gpt-decode.py` for offline parser checks.

For per-width costs, run a separate trace and summarize it.

```sh
python3 tools/bench-gpt-decode.py --trace 2>build/coding.trace
python3 tools/summarize-drafts.py build/coding.trace
```

The trace includes the warmup and only instruments adaptive CFLLM. For each
`Metal verify` line, `offered` excludes the anchor and `rows` includes
it. Accepted guesses equal `useful - 1`. Rejected rows equal
`rows - useful`. Skipped guesses never ran. Divide summed `us` by summed `useful` per width to
include corrections and failed guesses in the cost. The trace adds
logging overhead and should stay off during throughput comparisons.

## Measure full decode

Run the fixed C programming prompt with a 65,536-token context limit,
full vocabulary and 32 greedy steps after prefill. This excludes HTTP,
drafting and chat replay. Keep setup and trial zero separate. Compare
median tokens per second across trials 1–6 with tracing off.

```sh
make build/profile-decode
model=build/models/gpt-oss-20b.gguf
./build/profile-decode "$model" --expert-stream
CFLLM_METAL_TRACE=1 ./build/profile-decode "$model" --expert-stream 2>build/decode.trace
```

For the trace, select single-row positions 30–61 and discard the first
32 samples. Divide summed GPU time by summed total time. Queue time
starts before commit, so adding commit again double counts it. The
CPU wait includes GPU execution. Only the interval from GPU completion
to CPU resumption counts as wake time.

To check correctness across builds, append a fresh reference path to
`--expert-stream` and reuse that path for the next build. The first
trial saves all 201,088 FP32 logits after prefill and each decode step
(about 25 MiB). Later trials compare all 33 rows byte for byte. These
runs include logit copies and should be timed separately.

## How to measure

On Apple silicon with the GPT-OSS GGUF installed, from the repository root run

```sh
make build/profile-waits
./build/profile-waits build/models/gpt-oss-20b.gguf --compare-experts
./build/profile-waits build/models/gpt-oss-20b.gguf --compare-down
./build/profile-waits build/models/gpt-oss-20b.gguf --compare-widths
./build/profile-waits build/models/gpt-oss-20b.gguf --compare-tails
./build/profile-waits build/models/gpt-oss-20b.gguf --compare-grids
./build/profile-waits build/models/gpt-oss-20b.gguf --compare-bias
make profile-tiles
for i in 1 2 3; do
    ./build/profile-waits build/models/gpt-oss-20b.gguf > "build/lookup-waits-$i.csv" || exit 1
done
python3 tools/summarize-waits.py build/lookup-waits-1.csv build/lookup-waits-2.csv build/lookup-waits-3.csv
python3 tests/check-parallelism.py
```

[Profiler](../tests/profile-waits.m) · [Measured summary](metal-waits.csv) ·
[Aggregate script](../tools/summarize-waits.py)

The optional `--compare-experts` run alternates independent and paired
gate/up projections over the same fresh 309-token lookup. Discard trial
zero for both paths. Each pass must reproduce every vocabulary logit.
The `--compare-widths` variant rotates maximum prompt widths of 4, 8
and 16 with expert pairing enabled and checks the same logits.
Use `--compare-tails` to alternate between one command and the old
8/4/remainder schedule at lengths 5–7 and 9–15. Both paths start at
position 128 after the same lookup prefix and score the final row.
Discard trial zero and pair the remaining times by trial and length.
The benchmark fails if any of the 201,088 logits change within a pair.
Use `--compare-down` to hold gate/up pairing fixed while alternating
the down projection. The stage trace includes `prefill8` and `prefill16`
without a vocabulary pass, as well as the original four-row `prefill`.
Use `--compare-grids` to alternate between one and up to four concurrent
input blocks for the same sixteen-row Chapel projection.
Use `--compare-bias` to alternate between separate and fused projection
stores at the same grid width. The `fused` column is 1 for the normal path.

`make profile-tiles` compares two four-row calls, one eight-row call
and an experimental SIMD-group matrix implementation on the same eight
tokens. It checks every state row and, during verification, every
logit against serial decoding. Only the diagnostic enables the matrix
path. It records rounding changes even when every greedy winner agrees.
The timestamp profile uses `gate` for whichever gate pipeline runs.

Each ordinary forward uses one command buffer. The host clock covers
embedding and encoding, commit, synchronous wait, then candidate readback.
GPU start to end lies largely **inside** the wait. Subtract GPU duration
from wall time per observation before taking medians. That residual includes
submission, scheduling, completion notification and CPU work. It is an
upper bound on the time available to save by hiding host work alone.

A second forward uses one compute pass per dispatch with Metal stage
timestamps. It replays the bindings, compares every live final state and
all requested logits byte for byte, and fails on missing samples. Splitting
passes changes scheduling, encoder costs and cache behavior. Use the split
command for attribution only. Percentages divide by summed stage time in
each sample. Independent medians need not sum to 100%. For a stage share
`s`, the modeled multiplier for doubling that stage is
`1 / (1 - 0.5 × s × normal_gpu / normal_wall)`. This assumes its share
transfers to normal execution and other costs stay fixed. Group and member
rows overlap. Never multiply their modeled gains.

## Request path and waits shared by multiple kernels

| Boundary | What serializes progress | Experiment and correctness check |
|---|---|---|
| [Gateway](../src/gateway.c) | Each worker accepts, reads, runs or relays and writes one request synchronously. An idle accept is spare capacity. A slow reader can block `send_all` while requests queue. The route mutex covers selection. | Time client arrival, accept, body complete, model start, first visible byte and last flush separately. Compare one client with multiple clients and one stalled reader. Bound output queues and preserve disconnect handling. |
| Remote relay | Connect, upstream upload, poll and response forwarding occupy the same worker. Upstream first-byte time includes the provider's queue. | Compare direct provider and relay with identical warmed connections and request bytes. Separate route-lock acquisition from socket waits. |
| GPT-OSS admission | One worker owns mutable buffer bindings, command encoder, KV, prefix and completion snapshots. Idle preparation polls between tiles. | Isolate per-sequence state before batching independent requests. Share immutable weights. Test cancellation, different sequence lengths, two prefixes, memory per live sequence and p95 first-visible latency. Adding workers to the current globals is unsafe. |
| Load and warmup | GGUF metadata and vocabulary construction, safetensor index validation, Metal source/pipeline compilation, CUDA module load, weight upload and first-touch faults precede steady state. | Report process-to-ready, cold request and warm requests separately. Compare `--warmup` and demand paging with one resident model. Measure resident and wired bytes before prefetching. |
| Tokenization and formatting | GPT-OSS regex spans and BPE merges, Qwen4 chat tools, byte encoding, long-span merge heap, Stories encoding, JSON and SSE formatting run on CPU. Merges within a span depend on neighboring symbols. | Cache exact template token spans, partition only independent spans and join in order. Compare token IDs for whitespace, UTF-8, role boundaries and tools. Profile streaming under backpressure. |
| KV and prompt handling | GPT-OSS matches a contiguous prefix, restores local KV and grows global buffers by copying. Qwen4 clones prefix state including recurrent state and draft caches. Replayed completions avoid inference. | Count cached prompt and replay tokens separately. Record allocation, copy bytes and growth spikes. Test edits on either side of checkpoints and compare fresh logits. Keep replay out of throughput tests. |
| Generation | Layers depend on residuals. The next unknown token depends on the previous selection. Hidden reasoning and a different chat template can dominate time to visible output. | Compare identical weights, effort, context and answer quality. Count prompt, generated and visible tokens. Use [checked chat](../tools/bench-gpt-decode.py) with `--check cfllm` and [multi-turn client](../tools/bench-pmai.py). Separate first visible text, total time, latency per accepted token and aggregate serving throughput. |
| CPU sampling | Qwen4 greedy selection can use GPU peaks. Temperature sampling needs top-k heap/sort, cumulative top-p and a seeded draw. Stories sampling needs host logits. | Keep selection resident only with exact tie order, finite-score checks and reproducible RNG. Compare greedy, small k and full vocabulary independently. |

## Apple GPT-OSS dispatch map

[Metal kernels](../src/kernels/gptoss.metal) · [Host schedule](../src/models/gptoss-metal.m)

The 24 blocks run in order. A serial compute encoder enforces GPU dependencies
without a CPU wait per layer. Profiling names are the pipeline variables.
The standard grid uses 32-lane SIMD reductions. Within-group barriers only
synchronize that group. The final prompt tile pays for one prediction,
interior tiles skip the head, and verification predicts every live row.
On the host, `draft_width` checks cooldowns from longest to shortest.
`gpt_winner` scans Metal's winners in vocabulary order, preserving the
first index on ties.

| Kernel or algorithm | Parallel work and limiting dependency | Next test |
|---|---|---|
| `rms` and final RMS | One group per live row. Partial sums, group barrier, final scale, then broadcasts over 2,880 channels. Very few groups. | Fold loads into the next consumer only if normalization is computed once per row. |
| `qkv`, `linear`, Chapel `gpt_linear` | Four output rows per SIMD group, one token. Q, K and V share a grid. Output projection depends on attention. Weight traffic and reduction chains dominate the candidate work. | Measure BF16 reads, register occupancy and lane tails before changing the four-row tile. |
| `qkv_batch`, `out_batch`, `gpt_batch` | Aligned BF16 weights reused across up to four inputs per block. Prefill submits up to 16 inputs per command, verification up to four. Sliced unaligned weights use the vector path. | Compare active widths and fallback separately. Test tiled matrix operations with FP32 accumulation and exact selection checks. |
| `qkv_bias`, `out_bias` | The normal vector path uses `gpt_bias` and `gpt_residual` to add bias and optional residual on the lane that stores each output. Separate passes remain for the matrix and timing comparisons. | Compare final logits and time full prefill. Each aligned batch avoids 48 dispatches across 24 layers. |
| `rope` | Independent head pairs write rotated Q/K and plain V. Consumers need those KV stores. | Preserve global position, local bank offset and causal rows across 128-token boundaries. |
| `attention_heads` as `attention`, `attention2`, `attention8`, `window_attention` | One, two or eight query heads per group share KV. Local queries use two banks and a 128-position window. Global KV traffic grows with context. Softmax peaks, weights and value reductions have group barriers. | Retune at 128/129 and 512/513, and separately at 2K, 16K and 128K. A wider group cuts loads but may leave too few runnable groups. |
| `merge_attention` | Global chunks write partial values and masses. Each output merges chunks in order. Partial buffer capacity caps concurrent rows. | Compare extra scratch versus a tree merge at long context. Validate sink contribution and numerical drift. |
| `route` | A row group normalizes locally, scores 32 experts, synchronizes, then one SIMD group selects four ranks sequentially. | Count duplicate expert IDs per tile and preserve tie order and normalized scores. Route latency is distinct from projection cost. |
| `gate_up`, `gate_batch` | For each token, four selected experts each project 2,880 rows twice. SIMD groups unpack 90 MXFP4 blocks per row, reduce, clamp and activate. The batched path pairs successive occurrences of each expert across rows. The partner may have a different rank. Distinct routes limit reuse. | Compare paired and independent rows with the same IDs. Include rank lookup and stores. Check distinct, repeated and permuted routes. |
| `down_mix`, `down_batch`, `down_reduce` | Batches of one to three tokens mix four ranks through shared storage and a barrier. The model-free `make -s profile-experts` compares this path with `down_candidate` at four, five, six and eight rows per SIMD group. [Streaming results](rules/XP.md#vary-the-down-projection-tile-independently) depend on batch width. Starting at four tokens, project matching experts together and store partials by original rank. A second dispatch mixes ranks in order. | Include the partial writes, reads and dispatch in the comparison. Run `build/profile-waits build/models/gpt-oss-20b.gguf --compare-down` to alternate the paired and fused paths on a fresh prompt. |
| `vocab`, `gpt_vocab`, `vocab_batch` | Full 201,088 × 2,880 BF16 head streams 1,158,266,880 logical weight bytes per projection if every weight is read once. Verification amortizes across rows. | Test exact projection plus local argmax, including readback. Logical size does not measure DRAM traffic. |
| `vocab_pages`, `cf_vocab_pages` | Optional host page selection and indirect BF16 head. Skipping rows may change reasoning, continuation and winning IDs. | Keep opt-in. Measure misses on identical histories across languages and code with `make profile-decode`. Excluded from the full-vocabulary trace. |
| `winners` | Per-128-logit GPU candidates followed by CPU selection after command completion. | Check readback time before adding a device-wide second reduction. A faster argmax cannot avoid computing the scores. |
| `head4`, `gpt_head` | Reference path for testing the batched head. | Retain as an independent comparison. No steady-state credit for speeding up a test. |
| `gpt_draft`, `cf_verified_rows`, `cf_draft_delay` | Up to five recent matches vote on the continuation. Ambiguous short matches can abstain. A majority agreeing on three tokens can widen the draft. During backoff a smaller width with measured savings can still verify the prefix. | Include the correction in useful rows and drafting time in cost. Compare with serial decoding on the same prompt and verify every emitted ID. |

## Qwen4 and CUDA

[Model loop](../src/models/qwen4.c) · [CUDA launch groups](../src/kernels/cuda.c) ·
[Device kernels](../src/kernels/cuda/) · [Generation](../src/models/qgenerate.c)

These are source observations and [existing Thor measurements](qwen4-thor.md),
not new CUDA timings. In the archived 32-output eight-expert trace at
`b3d58e7`, 9,584 kernels and 4,057 host waits occupied a 1,484.4 ms
first-to-last interval with 878.6 ms summed kernel time. The difference
includes CPU work, page faults and scheduling. It is not a measured
recoverable delay. A different trace had 5.40 s between host launches
after waits and subsequent kernel starts. Compare the same revision,
clocks, residency, prompt, routing and speculation before assigning cause.

In the [newer traces](thor-reuse.md#where-the-stream-waits), a prepared
ARM64 CUDA target can cross both sublayer boundaries on one stream.
Snapshot workers share the primary CUDA context, loaded kernels, packed
weights and validated checkpoint views. Workers can publish an expert
view after validating all three matrices. Concurrent cold lookups use
their own batch without waiting for publication. Each worker owns a stream,
scratch buffers, prefix cache, CPU lanes and pending attention buffer.
Only the startup barrier waits for the entire pool. The forward call
owns expert inputs and launch slots for the following attention layer.
The CPU consumes router scores, DeltaNet coefficients, attention rows
and final logits after the corresponding projection completes. Keep PLE,
the first tile and KV growth outside deferred expert work.

For the native Qwen4 CUDA server, the startup thread finishes optional
warmup and transfers its decoder and device scratch to one serving
thread. That thread activates the shared context and uses its own stream.
The startup thread then sleeps in `pthread_join` for the server lifetime.
There are still exactly `-j` serving threads and workspaces. Run
`make check-qwen4-tiles` to exercise this handoff with a dirty decoder.

The upload has a context-wide fence. In steady state `finish` drains
the worker stream, including work enqueued before `run` or `pair`.
Stack arguments and output arrays can be read by device work until that
drain. To defer it, give in-flight launches independent argument storage,
retain every mapped input and fence the earliest host consumer. Device
ordering alone suffices between dependent kernels on the same stream.

| Kernel or algorithm | Parallel limit and consumer | Experiment |
|---|---|---|
| PLE, embedding, n-gram and table IDs | Token history and circular state advance in order. Key and value projections share a tile between the two causal passes. | Time lookups separately from the grouped projections. Preserve wrap, rollback and zero-length cases. |
| `bf16`, `prefill2`, `prefill3`, `prefill`, `prefill5`, `prefill6`, `prefill7`, `prefill8`, `promptproj` | One warp produces one channel for up to eight rows. For an odd matrix boundary or shifted input, `promptproj` schedules all eight-row tiles of a 128-channel strip together. Each width uses one grid, including all seven DFlash proposals. Shared inputs can group multiple projection descriptors. | Inspect register count, spills and reuse by width. Separate small projection launch time from large weight bandwidth. |
| `pack`, `tiled` | At load time each warp packs one 16 by 16 BF16 weight tile. One stream wait publishes all 140 matrices. Each projection warp computes 16 outputs across up to eight tokens with BF16 inputs and FP32 accumulation. The next consumer on the same stream reads the output directly. | Separate the 1,760 MiB checkpoint allocation and startup work from warm decode. Check shifted sources and compare serial and batched logits at every rejection point in the same precision mode. |
| `prompt16`, `promptqkv`, `prompt32`, `prompt40`, `prompt48`, `split24` | For 16 to 96 prompt rows, a warp shares 16 packed weight rows across two to six independent BF16 products with FP32 accumulators. Recurrent updates stay in time order. Each output warp computes four tokens for a pair of channels. Issue all windows of a 128-channel strip together for cache reuse. | Check all eleven block lengths against unpacked projections, all five draft inputs, live KV, convolution history and the next logits. Stop before a checkpoint or logit-producing tile. |
| `split4`, `split8` | Each warp projects two adjacent BF16 channels over four positions. For longer tiles a second group processes the last four tokens of each 128-channel strip. Only this group stores the overlap on five to seven tokens. | Compare every width with serial predictions at each possible rejection point. Check alignment and grouped projection boundaries. |
| `ple` | Each CUDA lane updates one of 8,192 channels in time order across up to eight rows. Use the finished key and idle mixer buffers for normalized and gated values. The host resolves only the channels flagged by the warp masks. | Check all nine initial ring positions, FP32 history, cancellation and tails against the CPU path. |
| `hcdown`, `hcdown8`, `hcfull`, `hctiled`, `hcmix`, `cf_hc_add`, `cf_gemma_bf16` | Four warps join down and injection terms. Each aligned eight-row block reuses two channels of weights across all eight tokens. One grid covers up to twelve such tiles. Five to seven rows use separate blocks for the first four and the remaining tokens. On CUDA, `hctiled` fuses the packed up projection and four-way gate reduction. CUDA already queues downstream projections on resident mixed rows. On ARM64 CUDA, `hcres` updates four residual streams per row and normalizes them for the next projection. PLE and final output still take host rows. | Compare the eight-lane square reduction and host injection sigmoid with the original CPU operations. Check tap bytes, CPU fallbacks and residual order before removing a fence. |
| `deltaconv`, `delta`, `gate` | After the first ARM64 CUDA tile the CPU can compute rate and decay from two 32-row projections while the worker stream produces packed QKV and Z. One decoder joins QKV and Z in 12,288-wide rows. Multiple workers keep two grids. The same stream runs convolution, DeltaNet, gating and output projection. | Keep all launch arguments and buffers live until the stream drains. Check the two small outputs before the wait, then compare gated rows, history and recurrent state byte for byte across layouts. Measure mixing through convolution at both worker counts. |
| `replay`, `cf_verified_rows` | Compare predictions in order through first mismatch or stop. On full acceptance of a wide tile, exchange the worker’s final DeltaNet state with the request. Otherwise one warp replays each saved value row in order, starting at the anchor if the original state was preserved. Each raw channel writes its final three convolution inputs once. | Track replay bytes per committed token. Exercise buffer growth and reuse with narrower strides, every rejection length, bonus, stop, PLE wrap and the next step. |
| `qcopy` | On a CUDA checkpoint clone, each Chapel lane copies two FP32 entries of a reused recurrent buffer while the host copies KV. Fresh buffers use a host copy to populate their pages. | Drain the stream before publishing or freeing the clone. Compare a dirty reused decoder against a fresh copy. |
| `qrope` | Each block normalizes a 256-channel target query or key and rotates 32 pairs. The worker queues attention behind it on the same stream. | Compare all four warp segments and the untouched gates with ARM64 at angle ring wrap. |
| `bdconv`, `bdlocal`, `bdmemory`, `bdmerge` | Block diffusion reads clean history and computes local weights before sharing a memory row across draft slots. The low-rank merge writes a separate projection shadow. | Check partial blocks and verify that draft work preserves target weights and history. |
| `cf_sampler_norm`, `cf_sampler_gru` | Chapel normalizes sampler inputs and updates the hidden state. Consecutive slots depend on the previous state. | Compare intermediate states and candidate IDs before parallelizing within a slot. |
| `qscore`, `qscoretile`, `qscore16`, `cf_qscore`, `q_select` | Pool four tokens into one key. Up to 2,051 visible positions bypass selection. Thor uses the ARM64 reduction order on CUDA up to 16,383 groups, then the original CUDA order. The latter threshold also enables Metal and other CUDA hosts. A grid reuses each key across up to eight causal rows. Metal dispatches independent Chapel queries in one command buffer and waits once per tile. CPU and MLX tiles distribute independent queries across the host pool. Each lane scores any CPU rows, ranks up to 4,096 nonnegative group scores by stable radix sort and appends the causal tail after the best 512 groups. Larger inputs use a private heap. | Measure pooling, four dots per group, completion, copying, selection and gather separately. Return stable top IDs from device or keep small scans on CPU. Test ties, group boundaries and partial tails. |
| `attention`, `attnmerge` | Each warp reads a KV row once for four query heads with independent online softmax states. Four warps cover all 16 heads in a split. Short rows skip excess splits. Each merge channel visits partitions in order and gates the result. Eight-row attention tiles share a final prompt projection. | Sweep split size and sparse gather locality. Compare selected indices, softmax masses and long-context error independently. |
| `cf_budget_experts`, routed and shared experts | Host ranking, normalization, expert binding and sparse page residency precede projection. Widths 4/6/8 change useful work. Shared expert does not depend on selected IDs. | Start shared projection during CPU routing if scratch and argument lifetimes allow. Compare cold pages, route skew and active widths. Keep approximate mass explicit. |
| `experts`, `expertdown`, `expertgroup`, `groupdown`, `expertgroup110`, `groupdown110`, `expertmix` | The sm_110a variants decode E2M1 weights and E4M3 scales in registers. On aligned multi-row tiles a warp shares a matrix across up to four slots with the same expert ID and writes each original slot. Each warp reuses activations for gate and up or four adjacent grouped down channels. Ungrouped down uses two channels per warp. On a cold route the CPU pool prepares four or more new experts before launch. The shared CPU activation overlaps the two routed grids. Inactive warps skip pointers. The selected down rows and shared projection must both finish before the ordered weighted sum. | Measure warp utilization by width, hot expert collisions and gather cost. Queue chain already shares one completion. Do not count four removable waits. |
| `qroute` | A warp selects up to eight experts for one row. The first lane writes its gate. Only IDs and active counts need to reach the weight binder. | Check equal scores, the mass threshold and counts before binding experts. |
| `hctiled` | Each warp projects 16 consecutive channels of one mixer head. Four heads publish gates to shared memory before the block mixes their streams. | Include short tails where inactive lanes must reach the barrier. |
| `peaks`, `cuda_head` | Warp maxima over 512-score slices feed a host reduction. DFlash visits at most 16 slices in descending peak order. Compare tied candidates by original row. Sampled decoding may still need full scores. | Compare smaller device result, stable tie handling and finite-value checks. Avoid reading full logits in greedy mode unless another consumer needs them. |
| `draftconv` | Each channel reads one or two original rows. Deltas from a BF16 projection serve groups of 16 channels. The input filter runs before QKV or gate/up. The output filter adds directly to the residual. | Keep input and output disjoint. Filter the full tile before a split KV ring write. Compare logits, IDs and width with host filters for every proposal count. |
| `draftnorm`, `draftrope` | One block normalizes 2,048 channels or rotates a 128-channel query or key head. Eight lanes reproduce the ARM64 energy sums. All five layers share the host angle cache. Contiguous prompt appends process up to 96 rows together. Split ring writes keep eight-row tiles. | Retain each launch descriptor until the one stream wait. Test keys, values, residuals, filter coefficients and scores at every width, including a split ring write. |
| `draft`, `swiglu`, DFlash2, `cf_dflash_width`, `cf_dflash_wide` | Queue all five layers on CUDA for contiguous KV writes. At a ring wrap, the host applies the filters and rotary embeddings around split KV projections. Chapel stops scoring once the first four predictions qualify for eight rows or the joint probability falls below the threshold. Warp partial softmax needs a block join. Target taps and accepted rows feed the next draft. | Measure draft, target, replay and serial fallback per accepted output. Test low acceptance and context exhaustion. The projection is queued after attention. Gate, Chapel SwiGLU and down share one completion. |
| `mtpbank`, MTP | Bank selection depends on routing. Host activation and combination separate gate/up and down. Proposal and verification require the current hidden state. | Keep the activation between bank projections on device. Compare target-only, MTP and DFlash independently, with matched output IDs and memory budgets. |
| `stories`, `storypair` CUDA | One 512-thread block owns a sequence. Ordinary greedy chunks overlap host output. For a strong lookup match each half of the block runs one position. A block barrier publishes both KV rows before the causal scans. Sampling stops at the first mismatch. Reuse after cancellation must wait. | Increase independent sequences before widening a block. Measure latency and throughput by chunk size and concurrent clients. |

## CPU, compiler and placement

[Portable kernels](../src/kernels/qwen4.chpl) · [CPU helpers](../src/kernels/qwen4.c) ·
[Stories](../src/models/stories.chpl) · [Compiler contract](cfabric.md)

| Path | Limit | Test |
|---|---|---|
| Qwen4 CPU projections | One submitting thread and up to 16 lanes per request worker. Broadcast and join per parallel job. Below 500,000 matrix elements the dense path uses one lane. CPU tiles call projections per row. | Sweep lanes and shapes around the threshold. Record submit-to-last-worker time, load balance and bandwidth. Reuse weights across rows before adding threads. |
| `cf_dot`, `cf_energy`, `cf_gemma_group`, `qwen4_norm`, `qwen4_linear` | Vector accumulation reduces into a scalar. RMS needs the scale before a second pass. Row loops expose independent work. | Inspect SIMD reduction chains, alignment and odd tails. Measure memory throughput with matrices larger than cache. |
| `cf_bf16_dot`, `qwen4_nvfp4`, `gpt_route`, `gpt_moe` | Conversion, scale decoding, FP32 reductions and ordered experts. Scalar model references are correctness or inspection paths. | Check packed loads against independent reference data. Do not attribute reference-only runtime to production Metal. |
| `cf_ple_residual` | Each channel consumes the completed four-tap convolution. The caller copies the normalized row to the history ring before advancing to the next token. No helper barrier. | `make bench-ple` checks both evaluation orders against FP64 SiLU, including cancellation. |
| `cf_hc_silu_row`, `qwen4_silu`, `cf_swiglu`, `cf_hc_gate_mix`, `cf_hc_add` | Independent channels with exponential activation, ordered four-way mixing and repeated residual traffic. | Inspect vector math lowering and test fusing conversion or residual stores. Preserve numerical policy for exp, extremes and tails. |
| `cf_delta_conv`, `cf_delta_head` | Channels and output rows parallelize. Within a row prediction precedes the state update and output. Normalization joins rows. | Partition heads and SIMD the contiguous dimension. Include history restore and full multi-step comparisons. |
| `cf_attention_values`, `cf_sparse_values`, `qwen4_draft_row` | Time scan and softmax normalization, indirect sparse indices and rolling draft window. | Keep contiguous value channels hot, compare dense and gathered layouts, and charge for repacking. |
| `cf_stories_step` | CPU dot/project, RMS, rotate, attend, residual, activation and greedy selection operate on small 64-wide states. Eight heads and 512 vocabulary rows offer parallelism within a serial five-layer chain. | Compare SIMD and request-level concurrency against per-layer thread wakeups. Check seeded sampling separately. |
| CFabric generation | On arm64 macOS some Chapel modules lower through generated C. GPT draft helpers use native objects. Metal reductions and matrices use `../cfabric/src/frontend/chapel/metal.inc`, gated by shape, alignment and SIMD width. CUDA entry points compile to embedded PTX. | Run `make inspect-chapel` and inspect actual emitted loops, live accumulators, spills and scalar fallback. Separate shader compilation and driver JIT from execution. Change common lowering only with a reduced compiler regression and downstream timing. |
| ANE / Core ML experiment | The [Apple probe](../tools/bench-apple.py) measures a separate projection worker. Scheduling, IPC, layout and synchronization may outweigh accelerator time. | Compare an independent overlapping workload with foreground time and output error. A dependent projection cannot overlap its consumer. Verify placement before crediting ANE. |

A local `make bench` pass on the M1 Max (CFabric `394e7df59`) measured
2,048-wide CPU dot at 3,203.4 ns scalar and 334.0 ns SIMD, Gemma RMS at
4,253.2 and 638.4 ns, and HC SiLU at 4,983.6 and 4,987.5 ns. These are
hot microbenchmarks with seven rotated samples per shape. The activation
showed no gain. Inspect exponential lowering before tuning its loop width.

## Shared CUDA and HIP projections

[`kvattend`](../src/kernels/cuda/kvattend.c) assigns one warp to each
causal query head. Qwen3 uses 128 channels per head and GPT-OSS uses
64 with an attention sink. Both share eight KV heads. A lane keeps its
value sums in registers as the warp updates the online softmax. Check
the first visible key and the causal end for each row in a prompt tile.
The CUDA loop fetches sixteen independent keys and values before its
ordered reductions. HIP uses the single-key loop.

With Qwen3 CUDA Tensor Core inference, `kvpart` distributes prefixes
longer than 256 tokens across up to 56 warps per head and row. Each
warp keeps a weighted sum, peak and mass. `fmerge` rescales them to
a common peak before division. Ranges depend on each row's causal end,
including tiles straddling a split boundary. Training and evaluation
retain the single-warp reduction for reproducible adapter checkpoints.
The split changes FP32 rounding. Test individual rows against replayed
tiles, an independent reference, and the staging slab bound.

`wideattend` uses one warp per row and query head for Qwen4 indexed
attention and Gemma 4 local or global attention. Check selected indices
and local ring wraparound. In staged feed-forward layers, `ffstage`
uses one warp per normalization row or one lane per activation product.

The [linear](../src/kernels/cuda/linear.c) grid uses four 32-lane
groups per block. Each group reduces one input and weight row in FP32.
The input is a contiguous tile of 1–32 rows. NVFP4 stores adjacent pairs,
MXFP4 stores opposite half-block pairs and BF16 expands in registers.
The Q4_K and Q6_K grids share a weight row over up to four input rows.
The same grids run in the HIP plugin. `tests/linear.c` checks tail groups,
the output stride, guard values and repeated use against a host reference
with tolerance `0.0002 * (1 + abs(reference))`.

The CUDA `nvone` and `nvrows` kernels consume full 256-column groups of
NVFP4. The first takes one row, the second up to four per warp. On Thor,
`nvone110` and `nvrows110` use the native scale conversion. Compare every
tile width with the FP32 path, including a partial final group.

With Qwen3 Tensor Cores, `nvpack` separates each activation into a rounded
value and residual. In `nvmma` or `nvmma110` a warp shares a decoded
weight fragment across both FP16 contributions. The head uses `bfmma`
with BF16 pairs. Preserve both FP32 accumulation steps. With indexed
MMA registers, one warp consumes the same weights across two 16-row
tiles. The packer still writes both padded activation tiles. Compare
combined projections with separate tiles including the second tile's
first and last active rows. Preserve the one-tile launch on older
compilers.

`linearpeaks` assigns one warp per row and vocabulary slice. Check invalid scores,
ties and the final slice before selecting a token on the host.

For Qwen3 backward passes, `rowgrad` accumulates a transposed BF16 or
NVFP4 projection. A lane owns one column or one packed pair and visits
the weight rows in order. Four sequence positions share each load.
Run `make check-linear-cuda` to check residual accumulation, partial
groups and a head wider than the gradient upload buffer.

On integrated CUDA devices with host page table access, the cache
can borrow aligned immutable weights directly. Keep each mapping alive
until all work on it has drained and the cache is released. Compare
startup and warm throughput separately with `CFLLM_CUDA_STAGED=1`.

A process owns one immutable mapping set. One mutex serializes the shared
cache and staging buffers across CPU expert calls and HTTP workers.
A projection uploads its tile, launches the grid and reads FP32 outputs
before releasing the lock. The resident weight budget is half the initial
free memory, or a quarter alongside the grouped HIP cache. On a miss
beyond that budget, row chunks fit a 32 MiB transfer buffer. Each HIP
TinyStories worker uses a separate stream and pinned input/output area
with its own KV and adapter copy. One block runs the `stories` grid.

## Radeon HIP projections

The native Qwen4 Radeon backend uses Chapel `gpt_batch` for row-major BF16
weights and FP32 input and output, with FP32 accumulators. It groups up
to ten disjoint outputs sharing 1–8 input rows. One 128-thread block
covers up to four rows of one matrix. Each 32-lane group reuses weights
across up to four tokens, then shuffles partial sums. FMA and tree order
can change rounding. The fixture checks every result against FP64 with
absolute and relative tolerances of 2e-5.

The model owns immutable mappings until exit. First access reserves a
weight span under a shared lock, capped at 2048 entries. The embedded
gfx1030 backend uses up to 75% of initially free memory and falls back
to the CPU on a capacity miss. The HIP plugin uses half for grouped
weights and stages projections that exceed this budget.
Each worker owns one nonblocking stream and matching pinned and device
buffers of 8,470,528 bytes each. A warm group transfers 4 × batch × cols
bytes in and 4 × batch × total rows out. One dispatch and one stream wait
precede copying to the CPU consumers. No device-wide wait is requested.
The [Radeon checks](radeon.md) include group wall time. GPU execution
and CPU wait still need separate profiling on hardware.

Inkling SQ15 groups Q, K, V, relative position and attention gate
matrices into a single launch. A three-bit selector per matrix picks the
corresponding input row after cross-pass control. All 48 visits use one
more launch each for the output projection. Resident SF4, S3 and S4
experts share two launches per visit for gate/up and down. An indexed
projection loads a lookup table into wave registers, reads four codes per
lane and applies BF16 scales per 16 or 64 elements. The CPU runs routing,
activation, residuals, attention and the three S5 experts. Up to eight
workers pack newly selected experts concurrently. Once the device cache
reaches its budget, remaining experts execute on CPU. The model reserves
2560 MiB of initial free VRAM for dense projections and runtime overhead.
Cold transfers and prefill are included in time to first token.

The HIP cache publishes immutable spans through an atomic index after
the upload completes. Readers probe a fixed table without taking the upload
mutex. A miss repeats the lookup under the mutex and reserves capacity.
Uploads happen outside the mutex. A duplicate waits for publication or
failure, while unrelated cold requests can continue.
`make check-hip-wave` covers simultaneous readers, a blocked upload,
budget and capacity limits, and 11 column counts through 515 across all
eight batch sizes. The simulator checks one input transfer, one dispatch,
one output transfer and one stream wait per group. It counts BF16 reads
to catch redundant matrix walks on partial four-token tiles.

## Inkling CUDA projections

CFabric emits the `inkproj` PTX kernel for NVIDIA GPUs. One warp computes
one output row, with four independent accumulators per lane and a final
warp reduction. Each group uses a pinned input transfer including the
argument table, one launch, one output transfer and one stream wait.
The single decoder owns the staging buffers. It passes device addresses
for dense BF16 weights and for packed SF4, S3 and S4 experts. Warp
shuffles select the four codes per lane from a register-held table.
The host performs attention, routing, activation and fallback expert work.

## Qwen3 CPU reference

The [decoder](../src/models/q3decode.c) uses the synchronous Qwen CPU pool.
Each lane owns contiguous output rows and one unpacked FP32 weight row of
at most 12,288 elements. Reuse that row across up to 32 adjacent positions.
The checkpoint, input tile and E2M1 lookup table are read-only during
dispatch. Complete all lanes before consuming the destination. Each
`cf_dot` reduction follows the build's FP32 SIMD order. The BF16 output
head widens in `cf_bf16_dot`. No GPU runtime is initialized.

The [Chapel operations](../src/models/qwen3.chpl) apply direct affine
`cf_q3_rms` over a 4,096-element residual or 128-element head, then
`cf_q3_rope` rotates each Q/K pair once. In-place normalization is safe
after the square reduction. `cf_q3_attend` has one writer per query head,
an exclusive FP32 scores row per lane and four query heads per KV head.
Only the prefix through that query's position is visible. Publish the
extended KV length once all 36 blocks and the final norm succeed.

## Qwen4 MLX attention

The decoder writes keys and values directly into per-layer MLX storage.
By default a Metal SIMD group processes 32 visible positions for two adjacent query
heads, sharing key and value loads while keeping eight channels per head
in each lane. The merge rescales each partial to the
joint peak before adding its mass and values. CFabric compiles the
Chapel `mlx_gate` loop into an inline Metal helper for the final division
and sigmoid. Each lane supplies its own eight channels. A tile that
crosses the sparse threshold uses each query's own causal list.

During single-token MoE decode, matching gate and up formats let adjacent
SIMD groups share a row. A threadgroup barrier makes both reductions
visible to the Chapel `mlx_swiglu` helper before writing one activated
value. Mixed formats and wider tiles use separate projections.

## Dense CPU rows

[Packed GGML rows](../src/kernels/ggml.c) expand one whole number of
256-value Q4_K or Q6_K blocks into private FP32 scratch. A lane can
reuse that row with `cf_dot` across a prompt tile. It never writes to the
mapped weights.

On ARM64, Flash and Gemma prefill use [NEON](../src/kernels/ggarm.c)
for Q4_K and Q6_K batches of at least eight tokens. Each worker owns
four-row tiles and 4 KiB of scratch. It expands one 256-column block
from each row and reuses it across the batch. Four tokens share each
vector load. Partial tiles use individual dots. Output stays in token
order, so the pool runs only the row dispatch. Run `make build/ggemm-test`
and `CF_GGEMM_BENCH=1 build/ggemm-test` to compare against per-row dots.
Add `CF_GGEMM_FULL=1` for full projection heights on ARM64.

For grouped Flash attention on ARM64, NEON expands one F16 key and
value per KV group. Query heads share the expanded rows. Gemma's
portable FP32 path accumulates a contiguous value row at a time and
advances the ring offset once per token. Run `make build/ggattention-test`
and `CF_ATTENTION_BENCH=1 build/ggattention-test` for timings and a
comparison against double-precision softmax.

Qwen3.5 CPU recurrence waits for convolution before dispatching independent
heads. Each worker calls `cf_flash_delta` on a private 128 by 128 state
slice. The Chapel row loop computes the prediction before overwriting
that row, so decode may update in place. Verification supplies a separate
destination for each step. The worker barrier precedes the next token.
`make check-chapel-reference` compares both modes with a scalar C loop.

Flash workers run `cf_swiglu` independently on each expert's gate and up
buffers. After the expert barrier, each ARM64 worker owns whole token
rows. It calls `cf_moe_pair` in top-k order, with independent channels
in a Chapel `forall`. The first pair initializes the row and an odd final
route uses a single scaled add. CFabric uses the existing worker pool
for thread parallelism. Native Chapel schedules the channel loop in
`make check-chapel-reference`.

In [dense.chpl](../src/kernels/dense.chpl), `cf_rms_row` finishes the
square reduction before any in-place writes. Each iteration of
`cf_rotate_halves` owns one pair. `cf_geglu` updates the gate in place
with an independent read-only up projection. `cf_attend_row` reduces
one query against a strided visible KV prefix. Each query owns its output,
and concurrent lanes need private score rows. The caller must finish
appending keys and values before dispatch. Run `make kernels` for packed
group order, rotation, normalization, gating and masked-tail checks.

## Gemma 4 Metal

`g4_prepare` assigns a Q, K or V head to each SIMD group.
`g4_attention` splits a head's visible positions across SIMD groups.
`g4_geglu` processes four channels per lane and `g4_post` normalizes
one row per threadgroup. `g4_pack_prompt` packs one column per thread
and pads to eight tokens. `g4_prompt_q4` and `g4_prompt_q6` map 16 and
eight output rows respectively to one SIMD group. `g4_q6` shares four
accumulators between rows and input tokens. `g4_verify_q4` and
`g4_verify_q6` process four output rows per group across the live
verification tokens. `g4_bf16` reduces one row per SIMD group.
`g4_draft_norm` reduces 1024 channels across four groups. `g4_top`
reduces 512 scores or partial peaks per threadgroup, breaking ties by ID.

## Gemma 4 CUDA

[`ggq4`, `ggq5` and `ggq6`](../src/kernels/cuda/ggproject.c) assign a warp to
one packed row and up to four input tokens. A lane decodes eight values
per 256-column block. Q4_K loads aligned words, Q6_K loads halfwords
because its blocks are 210 bytes. Each token has its own FP32 dot product
and full-warp reduction. The last group reads only live inputs.

For a single decode token, `g4mv4` and `g4mv6` assign one warp to
each output row. For speculation, `cf_g4_rows` limits the anchor and
proposals to the remaining budget and contiguous KV space. It stops
before an end marker. With Tensor Core support, verification can pack
as few as two inputs. Check end markers and ring boundaries across
the scalar and Tensor Core paths.

`cf_source_draft` looks for four emitted tokens in the current prompt.
It copies only the continuation shared by the matching locations into
a private draft. Target verification decides which tokens to emit.
`cf_code_spans` keeps tokenized identifiers, paths and numbers together
when matching tool arguments. `cf_copy_spans` finds bounded prompt
edits in private CPU scratch. A
matching proposal must still pass ordinary target verification. Rewind
KV before the first unverified input and check the next token after a
mismatch. `cf_g4_prefix` chooses the safe reusable KV length for partial
prompt tiles. `cf_g4_batch` joins prompt tiles while preserving attention
boundaries and one-row FP32 tails.

`cf_g4_window` adjusts the next verification width after each accepted
prefix. A complete tile can grow by four up to 16 rows. During profiling
`g4energy` assigns a channel to each thread and accumulates its squared
activations across successive tiles in stream order.

The Chapel assistant projection `g4draft` assigns each output row a
reduction over the embedding and preceding normalized state. It reads
the two BF16 weight rows directly. Check that the preceding state
belongs to the committed prefix before generating the next proposal.

For Tensor Core prompt tiles, `g4pack` packs FP16 input pairs in
16 × 16 fragments and zeroes inactive rows. `g4mma4` and `g4mma6`
decode Q4_K and Q6_K weights in the warp that consumes them. Eight
output channels share a warp for up to 32 rows. A second set of FP32
accumulators reuses the weights for tokens 17–32. Check the last partial
tile on both sides of the 16-token boundary. In `g4long4` and `g4long6`
each warp shares the activation registers between two groups of eight
channels. Compare all 64 channels at 33–64 rows against two short grids,
including every tail width and both weight formats. For combined prompt
and learned reply batches, `g4call4` and `g4call6` handle 65–96 rows.

With `CF_CUDA_MMA_SLOTS >= 12`, each lane accumulates up to twelve
independent FP32 fragments in registers. Check assembled register counts
and spills for both projections. Earlier compilers use one register
fragment and private shared memory for the others. A 128-thread block
reserves 14 KiB at 33–64 rows and a 64-thread block reserves 11 KiB at
65–96 rows. The single-token decoder uses neither layout.

Check every width against three short grids. The output head scores
only the final 64 rows at most. Keep the final prompt prediction in
FP32 and discard every draft row after the first mismatch.

For feature fitting, `cf_fit_prefix` matches whole prompt tiles between
adjacent examples. The replay stays inside the live KV window. Both
checkpoints keep their own KV. A CPU lane owns each complete layer's
statistics and matching slices of the saved prefix. Wait for all lanes
before overwriting the mapped feature buffers. Check weights and losses
with shrinking and growing prefixes across train and validation rows.

`g4norm` reduces one 5,376-channel row per block before updating the
residual. `g4rope` owns one query or KV head and reads the entire raw
projection before rotating pairs in place. Global heads use raw K for V.
`g4attend` assigns a block to each query head and key span, with space
for 1,024 shared scores. Each warp visits every eighth position. Sliding
heads read the visible window from a ring. Long global heads split the
prefix into spans and use `fmerge` to combine partial softmax results.
`geglu` uses the same Chapel `cf_geglu` loop as the CPU.

The GPU uses FP32 accumulation with FMA, parallel reductions and device
reciprocal square root and exponential approximations. Compare finite
kernel results within `5e-5 * (1 + abs(reference))`, and check causal
lengths, output bounds and greedy ties exactly. Near ties can decode
differently across backends.

## Backpropagation for attention adapters

In [lora.chpl](../src/train/lora.chpl), `cf_lora_project` adds a scaled
low-rank projection to the base result. `cf_lora_pullback` accumulates
both factors and the input gradient in FP32. Rank iterations share the
input gradient and run in order. Separate rows accumulate in sample order.

The [Qwen3 kernels](../src/models/qwen3.chpl) use contiguous FP32 rows.
`cf_q3_rms_grad` finishes both reductions before reusing its incoming
gradient. `cf_q3_rope_grad` owns one pair of channels per iteration.
`cf_q3_swiglu_grad` replaces both pre-activation rows with gradients.
`cf_q3_axpy` adds a scaled row to one private column range. For groups
of four weight rows, `cf_q3_axpy4` keeps each destination element in a
register across the four additions. Preserve their order and start with
the incoming residual. Check partial groups against single rows. During
`cf_q3_attend_grad`, one worker owns all queries sharing a KV head.
It recomputes probabilities on the visible prefix, writes a fresh query
gradient and accumulates key and value gradients across those queries.
The two probability scratch rows are private to the worker.

## Flash GGUF

For Metal greedy selection, `greedy_peak` assigns 256 scores to each
SIMD group. Each lane uses `flash_peak` to reduce eight integer keys.

On Metal, `packed_rows` keeps each SIMD group inside one matrix and
shares input channels across neighboring rows. `convolve` runs
`flash_conv` independently per channel before shifting its history.
`coefficients` reduces each head in a SIMD group. `recurrent_row`
sequences `flash_read` and `flash_delta` within each state row, processing
tokens in order. `normalize_delta` reduces the head and calls
`flash_swiglu` on four channels per lane. `residual_norm` reduces one
updated row per threadgroup. `prepare_qkv` normalizes and rotates one
head per SIMD group, caching K and V in half precision.
`causal_attention` splits a head's visible prefix across eight SIMD
groups before merging the online softmax sums.

Each worker queues up to eight prompt positions using a pinned host
ring. The stream orders the copies to a single device argument table,
the kernels and cache writes. Drain before ring reuse, cancellation or
reading the next token. `fbinary` uses a warp for two adjacent Q1_0
output rows during decode, sharing each lane's four input values. For
prompt and verification tiles it shares one row's signs and scales
across four positions.
For I2_S, `fquant` reduces each token's maximum absolute activation in one
block and `fternary` assigns a warp to each packed row. Each lane accumulates
four signed A8 products per byte. Q/K/V share a quantization pass and
a projection grid, as do the gate and up matrices. Both kernels use
request-local scratch.
`fproject` assigns a warp to each packed row
and expert or head slice. A single input uses the sliced projection
kernels for dense and routed K matrices. For four prompt rows, `fq4x4`,
`fq5x4`, `fq6x4` and `fbq8` share a decoded block across four accumulators.
The K kernels load pairs of adjacent activations and omit tail checks.
For large Q4_K grids, `fdual` reuses four activation pairs across two
neighboring output channels within the same expert or dense matrix.
For GLM Q4_K routed experts, `fglu` pairs the corresponding gate and
up rows instead. A warp reads the source token directly and writes
the SiLU product. Four selections share a token, including repeated
expert IDs on different prompt positions.
The Q8 kernel also handles one independent input and matrix per head.
GLM groups four prompt positions when dense weights support these kernels
and both per-head matrices use Q8. Each layer stores four latent keys
together, then uses a separate causal bound for each query. Four routing
warps select experts independently and the grouped expert grid retains
the 16 selections in token order. Two tiles fit in one stream interval.
The final prompt position and any short tail use the decode schedule.
For GLM lookup, `gpt_draft` supplies up to three candidate tokens
from this request. A complete proposal shares one four-position graph
with the committed anchor. The four vocabulary rows reuse the attention
scratch. Greedy verification reduces them with `peaks`. Sampled verification
uses a separate graph to copy four score rows, then draws from the
target up to and including the first correction. After
`cf_verified_rows` finds the first mismatch, the worker keeps only the
verified KV prefix and emits the target correction. A new request
discards pending predictions before attempting prefix reuse.
`fnorm` uses one block per row, `frope` one lane per rotary pair,
`fstore` one lane per GLM cache pair or ordinary cache channel and `fattend` one warp per head
for the first 32 positions. Longer contexts split each head over 32–128
warps. GLM uses `fmla` to group all 20 heads reading the same latent
keys, splitting into 16 spans after eight positions. From position
513, `fmlapair` gives each warp two adjacent heads over one of 32 spans.
Both heads reuse each key and maintain independent softmax accumulators.
Four FP16 channels for the same lane share one aligned load. The rotary
tail uses two. `fmerge` reads eight spans at a time and rescales partial
softmax sums in order before gating. CUDA graphs
are private to each worker and keyed by the launch sequence and sizes.
`froute` uses one warp for deterministic selection across 64 or 128
experts. `fvec` assigns one lane to each residual, activation or mixture
channel. Greedy generation uses `peaks` and a host reduction. For
sampling and constrained decoding, the worker skips that reduction and
queues the logits copy to a private pinned row on its own stream. One
stream wait makes the row available to the CPU sampler.
For Qwen3.5, `fconv` owns the history of one channel per lane and
`fdelta` updates one row of recurrent state per warp in sequence order.
A four-position verification pass rotates both outputs through four
state buffers. Select the buffer after the last committed input before
the next projection. Test every rejection point on separate and fused
projections, including the next token after a correction.

The Flash `fsq4`, `fsq5`, `fsq6` and `fq8` projections select an expert or
head per warp. `froute` distributes the router scores over 32 lanes,
reduces the score and ID separately, and normalizes selected probabilities
in order on lane zero.

GLM-4.6V runs the encoder before the decoder. `vpatch` computes one
patch channel per warp. `vgrid` reorders channels or rotates one pair
per lane. `vlinear` computes eight patches by 16 channels per warp on
FP16 Tensor Cores. `vattend` uses one warp per patch and head with a
bidirectional softmax. `vpost` normalizes one merged patch per warp.

## Text diffusion

Each worker owns one canvas. A block reads a frozen prefix and all live
positions in that block. Only finalized blocks enter the prefix. For
block diffusion on CUDA, a prompt ending mid-block shares its last
projection tile with the first noisy rows. Prompt queries stop at the
prompt boundary. Noisy queries see the full tile. Later steps only
recompute the noisy region. The final refresh still rebuilds the entire
block before the next block reads it. Full-context attention recomputes
every position on each pass. The CPU pool splits
FP32 output rows in `cf_diff_project`, using 4 by 4 NEON tiles on Arm.
Chapel SIMD reductions handle portable projections and tails. `cf_diff_norm` normalizes independent rows.
`cf_diff_grad` assigns disjoint rows of both gradient matrices
to lanes. Each lane accumulates examples in order.

Qwen3 CUDA uses `diffpoint` for lookups, gathers and compact residuals.
`diffrope` normalizes and rotates one head per warp in a shared Q/K
launch. `diffnorm` reduces one 1024-wide
row per block. `diffattend` assigns a query head to a warp, computing
four independent scores together. At 64 or more query rows, `diffdual`
shares K/V reads across the two query heads for each KV head, computing
six scores per head together. Both schedule groups of eight query rows
in KV-head order to share cache lines. Remaining rows stay in token order.
Both apply online softmax in position order over the prefix and current
block. `diffmma` unpacks Q4_0 weights
into FP16 fragments in registers. Alternatively, `diffpack` prepares
aligned BF16 fragments or 32 by 64 Q4 tiles once. Each Q4 tile holds
four 256-byte fragments followed by 128 bytes of scales. Two adjacent
lanes read the same four scales in one 64-bit load, one per fragment.
In `diffq4`, each lane converts 16 nibbles per fragment directly into FP16 MMA
operands with packed half arithmetic. Older compilers expand Q4 tiles
to FP16 at load time. `diffproject` splits
the inner dimension into eight independent sums for transformer layers.
With at least four CFabric MMA slots, a dense warp covers 32 tokens by
16 channels. The compressed Q4 kernel shares each activation across
four weight fragments using eight slots for 32 tokens by 32 channels.
For at most 16 live tokens, `diffq4short` uses just the first four
accumulators. Split Q4 projections launch two warps per block, while
the vocabulary projection launches four. Adjacent warps read the
same partition. The single-slot path covers
16 tokens by eight channels. All paths mask stores on partial tiles.
With multidimensional grid support, `diffinput` uses grid Y for the
16-token activation tile. Projections use X for the row group, Y for
the K partition and Z for the token tile. The only supported partition
counts are one and eight. Older compilers use flattened grids.
Q/K/V share a launch, as do gate/up. Each matrix owns eight consecutive
FP32 planes of its original token stride. They borrow the unused logits
buffer on the same stream until the final projection. The Chapel CUDA
loops use a fixed tree per element. `diffqkv` splits the query output
into two equal spans and writes one element of each span and each KV
cache directly from a single thread. `diffadd`
includes the residual update for output and down projections. `diffglu`
reduces both gate and up before writing their SwiGLU product. The
vocabulary projection has enough independent rows for one partition.
`diffpick` reduces a masked position across eight warps, choosing the
lowest ID on ties. Greedy generation returns just an ID and confidence
per hole. Sampling and head adapters retrieve full scores.

Packed denoising replays the 28 layers in a CUDA Graph on the session's
default stream. Six entries retain the exact prefix offset, tile
length and frozen row count, which determine the KV addresses, visible
keys and rotary angles. A refresh has zero frozen rows even if its
offset and length match the first denoising pass.
Embedding and selection run outside the graph because IDs, hole counts
and output positions change on each pass. The session drains its stream
before freeing graphs or buffers. Prefix refreshes can replay a matching
graph. One-off prefixes and single predictions launch directly. A direct
prefix stops once the last layer has written K and V. Repeated shapes
capture the full stack so the same graph can also serve predictions.
Neither token IDs nor previous answers are cached in graphs.
Causal and compact models use direct launches. Set `CFLLM_NO_DIFF_GRAPH=1`
for a direct comparison.
