# XP — lessons from inference experiments

For current choices see [optimization decisions](../decisions.md).
These entries record individual runs, including abandoned changes.
Compare revisions, weights, flags and workloads before reusing a result.
Use the [measurement checklist](MUST.md#verify-and-commit) for new runs.

| Topic | Selected experiments |
|---|---|
| Text diffusion | [Q4 tiles and first token](#share-q4-scales-and-combine-the-first-block-pass) · [CUDA Graphs and compressed Q4](#replay-diffusion-layers-and-keep-q4-weights-compressed) · [Group projections and fuse Chapel CUDA reductions](#group-projections-and-fuse-chapel-cuda-reductions) |
| Verification timing | [Count target heads and include optional replay](#count-full-vocabulary-heads-when-replay-is-optional) |
| Sharing loads across tokens | [Scratch addresses](#verify-shared-addresses-in-the-assembled-kernel) · [Eight-row mixer and expert factors](#share-the-mixer-weights-only-on-full-eight-row-tiles) |
| CUDA launch and register costs | [FP32 loads](#share-fp32-loads-at-four-tokens-and-measure-each-launch-shape) · [Shared memory](#time-the-full-projection-before-trading-registers-for-shared-memory) · [Launch arguments](#choose-cuda-launch-arguments-per-kernel) · [Registers](#check-register-use-after-removing-memory-reads) |
| Recurrent state | [CUDA PLE and routing](#include-the-host-fallback-in-ple-timing) · [PLE residual](#test-silu-rounding-after-the-residual-additions) · [PLE ring](#separate-the-ple-convolution-from-the-ring-update) · [DeltaNet state](#save-the-final-deltanet-state-for-wide-verification-only) · [Warp sharing](#share-accepted-deltanet-coefficients-across-a-warp) |
| DFlash2 proposal cost | [Rescoring](#measure-the-accepted-prefix-when-rescoring-dflash-candidates) · [Shortlists](#count-the-verification-passes-saved-by-a-draft-shortlist) · [Two vocabulary heads](#count-both-vocabulary-heads-in-a-cuda-trace) |
| Verification and fallback | [First and last tiles](#price-the-first-and-last-verifier-tiles-together) · [Recovery](#check-serial-fallback-on-prompts-that-recover) · [Fallback window](#reprice-the-fallback-window-after-speeding-up-verification) · [Width](#retune-verification-width-when-projection-costs-change) |
| Attention and expert routing | [Group order](#measure-expert-ordering-through-the-final-mix) · [Compressed keys](#reuse-a-query-load-across-four-compressed-keys) · [Route selection](#tune-route-selection-and-stripe-iteration-together-on-thor) · [Changed answers](#count-changed-answers-and-extra-tiles-when-cutting-expert-work) · [Vocabulary and reuse](#profile-vocabulary-and-expert-reuse) |
| Projection layouts | [NVFP4 scales](#decode-both-nvfp4-weights-and-scales-in-registers-on-thor) · [Packed projections](#test-packed-projections-at-every-verification-width) · [Working set](#profile-packed-projections-with-the-real-weight-working-set) · [Chapel conversions](#reuse-packed-conversions-in-chapel-matrix-projections) |
| Cold starts and concurrency | [Startup thread](#compare-the-startup-thread-with-a-serving-thread-on-the-same-core) · [Concurrent serving](#measure-packed-projections-at-serving-concurrency) · [Expert reads](#measure-expert-reads-before-and-after-listening) · [Decoder reuse](#reuse-a-cuda-decoder-allocation-on-short-requests) · [Shared context](#share-the-cuda-context-across-concurrent-requests) |
| Time accounting | [Exuo budget](#check-the-remaining-budget-on-the-full-exuo-server) · [Host and CUDA](#separate-host-work-from-queued-cuda-work) · [Gaps](#budget-device-time-separately-from-the-gaps) · [Visible latency](#measure-visible-latency-with-reasoning-enabled) · [Prefill and decode](#compare-prefill-and-generated-tokens-separately) |
| Prompt reuse | [New connections](#measure-cache-hits-across-new-connections) · [Cache limit](#follow-a-direct-conversation-across-the-small-cache-limit) · [Late edits](#reuse-a-long-prefix-after-changing-the-question) · [Resumed chat](#measure-resumed-chat-in-the-client) · [Effort reuse](#reuse-effort-across-resumed-chats) |
| Apple GPU | [M1 Max](#gpt-oss-20b-on-apple-m1-max) · [Bindings](#prepare-fixed-metal-bindings-once) · [MXFP4](#share-four-rows-in-the-mxfp4-expert-projection) · [Idle waits](#separate-metal-waits-from-gpu-execution-after-idle-time) · [Scheduling](#separate-metal-scheduling-stalls-from-prompt-work) |
| Conversation quality | [Checked answers](#compare-the-same-checked-answers-over-http) · [Coding turns](#time-a-twelve-turn-coding-conversation) · [Chat format](#match-gpt-oss-chat-formatting-before-comparing-reasoning) · [Automatic effort](#keep-automatic-effort-decisions-out-of-the-conversation-cache) |

## Share Q4 scales and combine the first block pass

On Jetson AGX Thor, compare CFLLM `255213f` with `7b5972d` using the
same greedy prompt and the default block size for each model. The new
build uses CFabric `0d5acf2dd` for paired FP32 stores.

```sh
./cfllm run qwen3-diffusion:0.6b --cuda --steps 16 -n 64 --repeat 12 \
  'Write a C function that returns the larger of two integers. Code only.'
```

The [raw samples](../thor-diffusion-tiles.csv) include four fresh
processes per model, in baseline, candidate, candidate, baseline order.
The medians include full prefill and exclude model loading and request one
in each process. The printed answers matched byte for byte between builds.

| Model | Block | Tokens / passes | First token (ms) | Request (ms) | Tokens/s | New tokens/s range |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3-diffusion:0.6b` Q4_0 | 32 | 64 / 21 | 7.26 → 3.83 | 121.21 → 102.45 | 528.0 → 624.7 | 573–663 |
| `qwen3-bd3lm:0.6b` BF16 | 32 | 64 / 21 | 12.42 → 7.29 | 189.12 → 182.43 | 338.4 → 350.8 | 335–366 |
| `qwen3-mdlm:0.6b` BF16 | 64 | 38 / 16 | 17.67 → 16.38 | 273.31 → 250.51 | 139.0 → 151.7 | 141–157 |

Q4 exceeded 600 tokens/s on 20 of 22 warm requests and averaged
621.2 tokens/s over their total elapsed time. The first request in each
process reached 530 and 548 tokens/s after loading. Q4 still emitted
invalid C. See the [fixed block size comparison](../diffusion.md#measure-speed-and-quality)
for power and a separate BF16 run that passed a syntax check.

Each 32 by 64 Q4 tile now has 1,024 bytes of codes and 128 bytes of
scales. The old layout repeated each scale twice. The new layout both
aligns fragment reads and keeps the original 18 bytes per 32 weights.
Paired output stores cut the full Q4 warp's store count from 32 to 16.
For long attention tiles, share K/V across both query heads. Keep
separate warps below 64 query rows to preserve parallelism.

The 27 prompt rows and first five masked rows now share a single pass
through all 28 layers. Only the five masked queries see the full block.
The prompt queries see exactly 27 keys. The graph key includes the
boundary so a later refresh can attend over all 32 rows. The number of
predictions stays at 21. In the third request of separate Nsight Systems
traces, this removed 449 launches. Median gaps between grids stayed at
0.032 microseconds. The two Q4 projection kernels together fell from
72.43 to 56.05 ms, leaving 21.74 ms in attention.

## Replay diffusion layers and keep Q4 weights compressed

On Jetson AGX Thor, compare CFLLM `2c0684f` with `d0b15e8`. The latter
used CFabric `61fdaacf1`. The measurements retain the original commit IDs.
After rebasing, the corresponding changes are CFLLM `d68261e` and
CFabric `57a7a2d84`. This compiler revision includes both packed FP16
pairs and multidimensional grids.
Use each model's default block size and keep greedy decoding unchanged.

```sh
./cfllm run qwen3-diffusion:0.6b --cuda --steps 16 -n 64 --repeat 8 \
  'Write a C function that returns the larger of two integers. Code only.'
```

The [raw samples](../thor-diffusion-graphs.csv) include four fresh
processes per model, in baseline, candidate, candidate, baseline order.
The medians exclude model loading and request one in each process.
All 14 warm requests per build include prefill. The printed answers
matched byte for byte between builds. Q4 still emitted invalid C.

| Model | Block | Tokens / passes | First token (ms) | Request (ms) | Tokens/s | New tokens/s range |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3-diffusion:0.6b` Q4_0 | 32 | 64 / 21 | 16.68 → 7.14 | 252.86 → 120.05 | 253.1 → 533.1 | 485–549 |
| `qwen3-bd3lm:0.6b` BF16 | 32 | 64 / 21 | 16.86 → 12.65 | 247.17 → 196.67 | 258.9 → 325.5 | 278–353 |
| `qwen3-mdlm:0.6b` BF16 | 64 | 38 / 16 | 20.98 → 17.72 | 323.97 → 266.21 | 117.3 → 142.7 | 137–147 |

At 500 tokens/s the 64-token budget is 128 ms. Q4 met it in 13 of
14 warm requests, averaging 528.1 tokens/s over their total elapsed
time. The first Q4 requests ran at 474 and 478 tokens/s after loading.
The CSV reports load time separately.
The [fixed block size comparison](../diffusion.md#measure-speed-and-quality)
also measures the causal model and samples board power.

Nsight Systems traced 167.2 ms inside 21 synchronous result reads on
the baseline BF16 request. Only 3.0 ms came after the last selection
kernel of each pass, summed across all passes. Device copies in both
directions took 0.056 ms. The queue held median 2.83 ms of work when
kernels were submitted. Spinning on the host would leave most of this
time unchanged. The gaps between grids totaled 32.9 ms.

Replay the 28 layers as one graph per pass. With
`nsys profile --trace=cuda --cuda-graph-trace=node`, the median gap
between successive kernels dropped from 2.46 to 0.032 microseconds on
the third BF16 request. Graph tracing itself adds host launch overhead.
Use unprofiled wall times for the table. The vocabulary scan fell from
9.86 to 1.70 ms and activation packing from 11.21 to 4.86 ms.
Use `CFLLM_NO_DIFF_GRAPH=1` to check direct launches.

The 21 predictions and three prefix passes read 27.67 GB of BF16
projection operands at the logical matrix sizes, including 21 vocabulary
heads. The projection kernels alone took 176 ms in that trace. For Q4,
decoding 16 nibbles per lane with one FP16 scale shrank the resident
device buffers from 1.771 to 0.952 GB. Sharing activations across 32
output channels and using two warps per split-K block helped narrow
projections. Keep four warps for the much wider vocabulary matrix.
The 16-token specialization used 62 registers per thread versus 84 for
the general Q4 grid on SM 110a. Neither spilled. Verify tile boundaries,
softmax order, masked vocabulary ties and guard values with
`make check-diffusion-kernels`.

## Group projections and fuse Chapel CUDA reductions

On Jetson AGX Thor, compare `7c5b608` with `d3c9707` using CFabric
`6df3009b7`. Run each model in four fresh processes in baseline, candidate,
candidate, baseline order. Use the same command with each binary.

```sh
./cfllm run qwen3-bd3lm:0.6b --cuda --steps 16 -n 64 --repeat 7 \
  'Write a C function that returns the larger of two integers. Code only.'
```

The [raw samples](../thor-diffusion-cuda.csv) include model load and the
first request. Exclude both from the medians below. Use the default
block size for each model. The printed answers matched byte for byte
between builds. The [fixed block size comparison](../diffusion.md#measure-speed-and-quality)
uses a different MDLM budget and reports aggregate throughput.

| Model | Block | Tokens | Median elapsed before → after | Median tokens/s before → after |
|---|---:|---:|---:|---:|
| `qwen3-bd3lm:0.6b` | 32 | 64 | 313 → 249 ms | 204.4 → 257.0 |
| `qwen3-diffusion:0.6b` | 32 | 64 | 316 → 244 ms | 202.8 → 262.1 |
| `qwen3-mdlm:0.6b` | 64 | 38 | 386 → 329 ms | 98.4 → 115.5 |

For a longer prefix, repeat “Please remember this number 17. ” 56
times and append “Which number did I mention?” Use the BF16 block
model and `--repeat 5`. For 466 prompt tokens and eight reply tokens,
median latency fell from 521 to 317 ms.

Nsight Systems counted 17,798 and 11,750 kernels including setup on
the 27-token BF16 block prompt. Grouping Q/K/V and gate/up, reducing
Q/K/V in a single Chapel loop, and fusing both residuals and SwiGLU
saved nine launches per layer. For 672 layer calls this removes 6,048
launches. The logits buffer holds split sums until the vocabulary head
runs, saving 3 MiB at block size 32. The 16-channel warp tile shares
activation loads and keeps four independent MMA accumulators. The
assembled kernel used 60 registers per thread with no spills on SM 110a.
Processing four attention scores together kept softmax updates in their
original order. Check that order and the tail stores with
`make check-diffusion-kernels`.

## Measure cache hits across new connections

On AGX Thor, run `etc/qwen4-exuo.toml` with four workers, CUDA, DFlash2,
32,662 draft rows and 142,742 target rows. Use the same three-turn
[pmai command](../testing.md#measure-a-conversation) with effort disabled and no pause. The
[client samples](../thor-pmai-reuse.csv) compare the baseline from
`87e5161` with the cache and scheduling changes through `414c01b`,
built with CFabric `0adfc72bc`. The client sent history on new connections
with no server session ID. Server logs confirmed the fresh input counts.

| Turn | Prompt | Fresh before | Fresh after | First token before, s | First token after, s |
|---|---:|---:|---:|---:|---:|
| 1 | 98 | 98 | 98 | 0.749 | 0.647 |
| 2 | 186 | 186 | 90 | 1.205 | 0.592 |
| 3 | 376 | 376 | 192 | 2.340 | 1.351 |

Fresh input fell from 660 to 380 tokens. Both runs generated 305 tokens
and accepted 37, 128 and 44 draft tokens by turn. GPU load varied.
Another CUDA chat overlapped the last measurement. Turn three finished
in 5.14 s after the change versus 4.60 s before, despite getting the
first token sooner. Use the token counts to check reuse and measure
decode throughput separately under a fixed load.

Keep the most recent idle decoder available for a sequential client.
Qwen4 keeps separate tool and conversation checkpoints of up to 8,192
tokens each per worker. The final prompt tile still produces the first
prediction. On CoPaw, saving the full prompt alone missed the next turn
because the prior assistant message omitted four thinking markers and
whitespace tokens. Saving the preceding recurrent state reused 19 of 23
tokens on CPU and CUDA. The extra banks draw from the Flash memory budget.
If space is tight, prefer the conversation boundary over exact repeats.

## Include the host fallback in PLE timing

On AGX Thor, compare the end of the PLE key/value projection with the
start of the next mixer. The interval includes the new convolution grid,
its stream wait and all calls to the original double exponential. Use
`python3 tools/thor-waits.py TRACE.sqlite --waits` to see the interval
and the kernel time inside it. A fast kernel alone can hide a slow handoff.

Run the [one-worker Exuo trace](#count-full-vocabulary-heads-when-replay-is-optional)
with CFLLM `d80cd6b`, CFabric `0adfc72bc`, 48 greedy tokens after
`def fibonacci(n):`, 142,742 target rows and 32,662 draft rows. Switch
one operation per experiment in the resident model, cycling forward
and backward. Keep equal numbers of complete requests for every variant
and drop rounds 0 and 1. Sum the medians at corresponding positions.
The [samples](../thor-ple-route.csv) include the warmups and the sum of
position medians. All 114 responses matched.

| Experiment | Intervals per decode | Warm rounds per variant | Before, ms | After, ms |
|---|---:|---:|---:|---:|
| PLE through the next mixer | 7 | 11 | 4.166 | 1.394 |
| Bind cached expert pointers directly | 280 | 11 | 2.541 | 2.454 |
| Keep selected scores in rank order | 280 | 7 | 2.613 | 2.424 |

For PLE both variants include the binding change. Each lane owns one
channel across the tile. Read all four taps before replacing the oldest
entry. Use the [residual rounding test](#test-silu-rounding-after-the-residual-additions)
and return a retry mask per warp. The CPU visits only set bits. The
middle half of the seven-interval sums moved from 4.124–7.729 ms to
1.380–3.042 ms. Offline `ptxas -arch=sm_110 -v build/ple.ptx` used 40
registers, no spills and three FP32 fused adds. Check `make check-qwen4-cuda
check-qwen4-tiles` at all nine initial ring positions and every tile
length, including cancellation, rejected suffixes and full commits.

The two expert experiments measure the same host interval, from the
stream wait returning to submission of grouped gate/up. Compare each
with its own control. Skipping only the maximum's exponential took
2.621 ms. The ranked prototype inlined the insertion loop at both sites.
Unrolling its comparisons took 2.405 ms. Keep the shared insertion
helper and strict comparisons for tied scores.

A first PLE capture stopped on request 15 with CUDA error 719. The
kernel journal recorded Xid 109 (`CTX SWITCH TIMEOUT`) at the same time
for the trace's process. Exclude that partial capture. A fresh 32-request
capture matched throughout, as did six rounds of the twelve worker
prompts on four simultaneous clients. CUDA memcheck reported zero
errors for `cf_ple` in the CUDA kernel test. These checks do not establish
the cause of the driver timeout.

Run `python3 tools/thor-codegen.py` after rebuilding. The PLE adapter
compiles the same loop and warp ballot with NVCC. Both offline kernels
used 40 registers without spills. The CFabric and NVCC versions had
197 and 261 non-NOP instructions respectively, with different unrolling.
Use timings for a speed comparison.

Switch binding, selection and PLE together between the original and
`d79d2d4` + `b7158b9` + `912d21d` on that same base. In the combined
trace, all 40 replies matched. Over 17 complete warm rounds per variant,
PLE took 4.090 → 1.370 ms and the host interval before grouped experts
took 2.504 → 2.338 ms. Together they saved **2.886 ms** across a decode.
This includes the cost of seven additional launches and stream waits.

For the [unprofiled HTTP runs](../thor-ple-server.csv), use one client
and switch variants at request boundaries in ABBA BAAB order. Skip
eight warmups per run. Pair consecutive requests and subtract the
baseline in each pair. The table shows median decode tokens/s and
paired differences. GPU and CPU traffic changed during the tests.

| Run | Workers | Before | After | Median paired change | Wins |
|---|---:|---:|---:|---:|---:|
| Busy | 1 | 18.03 | 16.80 | +0.49 | 12/20 |
| Busy | 4 | 123.76 | 116.85 | −0.63 | 9/20 |
| Repeat | 1 | 103.80 | 112.77 | −0.91 | 15/32 |
| Repeat | 4 | 85.43 | 92.34 | +3.48 | 17/32 |
| Later | 1 | 125.39 | 126.42 | +1.09 | 16/24 |
| Later | 4 | 129.45 | 131.05 | +1.29 | 14/24 |

The later runs had paired interquartile ranges of −1.45 to +5.77 and
−1.69 to +3.93 tokens/s. The standalone server without the comparison
switch measured 132.20 and 124.04 decode tokens/s for one and four
workers respectively over 48 warm requests each. All 464 HTTP replies
matched and each accepted 40 of 45 proposals. These measurements do
not establish sustained 150 tokens/s.

## Check expert load changes against end to end time

Use the [same one-worker trace](#include-the-host-fallback-in-ple-timing)
on the original base. Sum position medians across the 280 grouped
gate/up and 280 down projections. Compare variants within each run.
Every output matched in the following sweeps.

- Across 48 requests, replacing two aligned 64-bit activation loads with
  one 128-bit load reduced gate/up register use from 64 to 56 and static
  load count from 68 to 53. Gate/up time rose from 64.72 to 77.70 ms,
  down from 31.33 to 32.61 ms. Combining two E4M3 scale conversions
  without changing activation loads took 65.08 and 32.42 ms.
- Across 68 requests, bypassing L1 with `.cg` raised gate/up time from
  64.57 to 112.18 ms and down from 31.28 to 49.74 ms. Read-only loads,
  eviction hints and 128 or 256 byte L2 prefetches gave no win.
- Across 40 requests, interleaving gate/up weights by pairs and down
  weights by fours reduced projection time from 86.63 to 84.96 ms.
  The sum over all kernels rose from 290.00 to 293.33 ms and median
  decode fell from 142.09 to 140.23 tokens/s. Keep the mapped weights.
- Across 65 requests, the seven full vocabulary heads took 24.67 ms
  at 128 threads, 28.23 at 64 and 32.87 at 256. Across another 66
  requests the eight-token split projections took 56.64 ms at two
  warps per block and 56.49 at one. Keep the 128-channel strip and
  two warps. At 512 and 1,024 channels the times rose to 66.95 and
  74.04 ms.
- Raising the packed DFlash wide-tile survival threshold from 0.3 to
  0.4 added one target pass over twelve worker prompts and three over
  sixteen additional prompts. Both accepted 867 of 2,656 proposals.
  Keep 0.3 and compare verification passes alongside acceptance.

## Count full vocabulary heads when replay is optional

On AGX Thor the seven Exuo verification passes now launch just three
`cf_replay` kernels. Four passes reuse their final DeltaNet state.
End each block after the target `cf_peaks` and any immediately following
replay. Identify the target by the preceding 35,686-block projection
for 142,742 rows. Recompute that grid when the vocabulary or kernel
changes. Start decode after the prompt peak and charge drafting to the
next verification block.

Use the [same isolated build](#verify-shared-addresses-in-the-assembled-kernel)
through `c468dbe` with CFabric `631af4f95`. Run
`nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-flush-interval=1000 ./cfllm -j 1 -p 19816 etc/qwen4-exuo.toml`.
All 18 greedy 48-token Fibonacci responses matched. The capture contained
13 complete decode windows with the same 5,295 launches and grids.
Drop four warmups. The [trace samples](../thor-exuo-budget.csv) include
the sum of medians at corresponding positions in the last row. These
independently aggregated columns need not sum to the median span.

| Work per decode | Count | ms |
|---|---:|---:|
| Grouped expert gate/up | 280 | 65.06 |
| Grouped expert down | 280 | 31.33 |
| Packed QKVZ | 210 | 44.04 |
| Full target vocabulary | 7 | 23.11 |
| Host between the wait return and next launch | 640 | 9.19 |
| Of that host time, PLE after key/value projection | 7 | 4.14 |
| Of that host time, preparation before grouped experts | 280 | 2.51 |
| Wait time remaining after the last grid | 640 | 0.60 |

Use the same-thread intervals in `tools/thor-waits.py`. Host preparation
includes all work in each interval. Do not count those intervals again
as kernel time. The first and last blocks took 40.82 and 40.24 ms,
and the five middle blocks took 54.19–55.36 ms each. Compare the number
of blocks actually removed before crediting a draft improvement. Use
unprofiled HTTP pairs for throughput.

## Verify shared addresses in the assembled kernel

CFabric `631af4f95` tracks CUDA scratch pointers within each function.
Only a direct scratch allocation or a local whose every live assignment
is a scratch allocation qualifies. Arguments and mixed sources keep
generic addressing. Use a fixed base and index the second half of a
tile with a constant offset. The compiler can fold that offset into
`ld.shared` and `st.shared` with a common 32-bit block-relative index.
Converting a generic address back to shared at each access saved no
time across the affected launches in a first sweep (38.31 → 38.34 ms).

Run `make cfllm && python3 tools/thor-codegen.py` on AGX Thor. With
CFLLM `c468dbe`, the full mixer has 16 `STS` and 16 `LDS` instructions,
20 global loads and 557 non-NOP instructions versus 653 before shared
addressing. The offline NVCC adapter has 491. The short mixer now has
417 versus NVCC's 413. None spilled. The residual kernel dropped from
36 to 27 registers and draft normalization from 40 to 32.

Use the [same Nsight and HTTP protocol](#share-the-mixer-weights-only-on-full-eight-row-tiles)
on the full vocabulary. First vary only the scratch addressing in the
affected kernels. Keep the full mixer base fixed for both shared
variants. Of 48 matching requests, 45 complete decodes gave 13 rounds
per variant after two warmup rounds. Sum medians at matching positions.

| Kernel | Launches | Generic ms | Block-relative ms | Folded offsets ms |
|---|---:|---:|---:|---:|
| Draft normalization | 70 | 0.743 | 0.681 | 0.680 |
| Residual and normalization | 546 | 7.491 | 7.094 | 7.020 |
| Eight-row mixer | 400 | 13.032 | 12.906 | 12.925 |
| Four-row mixer | 160 | 5.373 | 6.330 | 6.324 |

Retune the four-row mixer before adopting the compiler change. Across
eight variants all 68 responses matched. Compare six complete rounds
per variant after two warmups. The original took 5.051 ms. Folded
offsets took 6.133 ms and passing arguments by value alone with those
offsets took 6.503 ms. With arguments by value, streaming the four
weight stripes took **4.748 ms**. Two stripes took 4.774 ms and one
took 6.486 ms. The two-output kernel took 4.830 ms. The middle half of
[per-request sums](../thor-shared-address.csv) moved from 5.103–5.222
to 4.768–4.931 ms for the selected four-stripe path.

Finally switch all changed kernels together in ABBA BAAB order. Compare
the CUDA kernels from `87fb165` and CFabric `4e1247659` with `c468dbe`
and CFabric `631af4f95` in the same resident model. Keep the host fixed
at the original snapshot plus these changes. One client, discard eight
warmups per run. All 176 responses matched and every request accepted
40 of 45 proposals. The four-client check also matched all 24 outputs
over twelve prompts.

| Run | Workers | Decode tokens/s before → after | HTTP tokens/s before → after | Decode wins |
|---|---:|---:|---:|---:|
| Single worker | 1 | 143.12 → 145.85 | 131.78 → 134.34 | 18/20 |
| Busy GPU | 4 | 93.98 → 87.09 | 84.86 → 77.94 | 13/20 |
| Repeat | 4 | 138.47 → 141.61 | 127.65 → 129.94 | 32/36 |

Keep the [busy run and repeat](../thor-shared-server.csv) together.
Competing GPU jobs changed during the first four-worker run. Across
both runs the median paired decode gain was 3.125 tokens/s, with the
middle half from 1.34 to 5.90. This describes one prompt and client.

## Share the mixer weights only on full eight-row tiles

On AGX Thor, CFLLM `5c9d3a4` uses 130 blocks of 128 threads for eight
aligned FP32 rows. Each block reads two BF16 weight rows once and
computes all eight tokens in the original reduction order. This saves
260 × 8,192 × 2 logical weight bytes per launch, or 1,625 MiB over 400
launches. Physical traffic depends on the cache. With CFabric `4e1247659`,
`ptxas -arch=sm_110a -v` reports 64 registers and 8 KiB of shared memory
versus 40 and 4 KiB, one barrier each and no spills.

Keep the two four-token groups for five through seven tokens. Rotating
through 24 matrices for 32 pairs after two warmups, a guarded eight-row
loop with one stripe took 45.80, 50.16 and 58.26 µs respectively.
The existing split took 41.12, 44.35 and 55.85 µs. Shifted inputs keep
the scalar path. For a full tile, unroll two stripes with streaming
weight loads. Unrolling one, four or eight took 14.09, 13.48 or 13.90 ms
per decode versus 12.57 ms for two.

In the grouped NVFP4 gate and up projection, load the two adjacent FP32
factors as one aligned pair before selecting the active token slots
(`34fc63e`). Static global loads fell from 79 to 68 at 64 registers.
Computing the group from the block index removed 40 warp synchronizations
and used 48 registers but took 58.86 ms. Keep warp indexing. Leave the
down projection alone. In a separate sweep, moving its scalar load
earlier raised its time from 30.79 to 31.85 ms.

Profile each change separately against `87fb165`. Start the server with
`nsys profile --sample=none --cpuctxsw=none --trace=cuda ./cfllm -j 1 -p 19816 etc/qwen4-exuo.toml`.
Send 60 greedy `/v1/completions` requests for 48 tokens on
`def fibonacci(n):` per sweep. Cycle through variants forward then
backward in one process. All responses matched. Each trace captured
58 complete windows from the prompt peak through the final replay.
Drop two rounds per variant and incomplete rounds. Sum the median GPU
durations at each matching position over seven gate or six mixer rounds.
The route span runs from the end of the router projection through
expert mixing and includes gaps and both expert projections.

| Work | Calls | Original ms | New ms |
|---|---:|---:|---:|
| Grouped gate and up | 280 | 56.645 | 55.566 |
| Route span | 280 | 100.228 | 98.651 |
| Eight-row mixer | 400 | 17.332 | 12.572 |

[Per-request sums](../thor-eight-rows.csv) also show the spread.
The middle half of the mixer sums moved from 17.52–17.91 to
12.69–13.24 ms. For gate and up it moved from 57.24–57.34 to
56.20–56.35 ms.

Without profiling, run `./cfllm -j 4 -p 19816 etc/qwen4-exuo.toml` and
repeat with `-j 1`. Switch both kernels together at request boundaries in
ABBA BAAB order. One client, 48 requests per worker setting, discard
eight warmups. All responses matched with 40 of 45 proposals accepted in
seven blocks. Other jobs shared the GPU. Use the [paired samples](../thor-eight-server.csv)
to check variation before extrapolating these medians.

| Workers | Decode tokens/s before → after | HTTP tokens/s before → after | Decode wins |
|---:|---:|---:|---:|
| 4 | 138.84 → 139.36 | 127.32 → 127.84 | 14/20 |
| 1 | 142.32 → 145.95 | 130.96 → 134.15 | 16/20 |

Keep the 142,742-row target for comparisons. In separate runs with
`--vocab 32768` the target shrank to 32,662 rows. Median decode reached
149.48 tokens/s with four workers and 152.48 with one on the same
Fibonacci prompt. A four-client check across twelve prompts twice
matched only 8 of 24 reference responses with the reduced vocabulary.
The full target matched all 24.

## Share FP32 loads at four tokens and measure each launch shape

CFLLM `a882630` reuses each aligned FP32 input pair across two BF16
output channels for four tokens. Keep the eight partial sums per dot
and the serial projection's reduction order. Check every group boundary.
An even total can hide an odd-sized matrix in the middle. Both paired
grids use 64 threads per block on the same 64 to 12,288 output range.
At four tokens a block covers four channels. At eight tokens the
second half of each 128-channel strip revisits them for tokens 4..7.
Keep single-channel launches for shifted inputs and larger vocabularies.

On Thor with CFabric `464249bde`, the four-token grid uses 121 registers
versus 96 for the offline NVCC adapter. At eight tokens the counts are
128 and 96. All four sm_110 builds have zero spill stores and loads,
64 FFMA and 40 shuffle instructions in the disassembly.

For a 48-token greedy Exuo completion of `def fibonacci(n):`, alternate
the original and paired launches in one server in ABBA BAAB order.
Keep the full 142,742-row target and 32,662-row draft. A one-worker
Nsight trace returned 46 matching responses. Compare 21 complete
decodes per variant after discarding the first of each. Sum medians at
corresponding positions between the prompt peak and the final replay.

| GPU work | Calls per decode | Original ms | Paired ms |
| --- | ---: | ---: | ---: |
| Eligible four-token projections | 284 | 15.280 | 14.507 |
| Eligible eight-token projections | 811 | 56.670 | 56.356 |
| All kernels | 5,295 | 299.623 | 299.061 |

Separate device savings from request variability. In the profiled run,
median decode after eight warmups moved from 138.20 to 136.76 tokens/s.
In a separate four-worker run without profiling, one client completed
48 matching requests. Each accepted 40 of 45 proposals over seven tiles.
After eight warmups the paired grids won 12 of 20 comparisons, with
median decode moving from 136.67 to 138.37 tokens/s and median loopback
output moving from 125.81 to 126.95. Other jobs shared the GPU during
testing. These measurements support a small kernel saving. The server
rates remain sensitive to load.

## Time the full projection before trading registers for shared memory

On Thor, one warp in `split8` holds eight partial sums per dot for
two channels and four tokens. Splitting the work across four warps
reduced the register count from 128 to 40 with no spills in either
sm_110 assembly. The block then had to exchange 1,024 FP32 sums through
shared memory and synchronize before reducing. The same 811 projections
took 81.20 ms instead of 57.53 ms. Unrolling the four-warp loop twice
or four times took 84.56 or 84.45 ms. Keep the warp reduction local.

Check packed Chapel projections for the same tradeoff. Issuing four
sets of weight and activation loads before four ordered MMA instructions
still used 40 registers. In the assembled code, weight loads for the
next tile still followed the preceding HMMA. Across 210 joined QKV and
Z projections the original took 47.295 ms and the four-tile loop took
47.236 ms. Two, six and eight tiles took 47.323, 47.390 and 47.260 ms.
These differences give little reason to expand the loop.

Both comparisons used CFLLM `711af8f`, CFabric `464249bde` and one
Exuo worker completing `def fibonacci(n):` greedily for 48 tokens.
Rotate the kernels inside one server, reversing order each round.
Match the 5,295 launches between the prompt peak and the final replay.
Sum the median GPU duration at each launch position. For the split
test use complete rounds three through five, and for packed projections
use rounds two through seven. All 30 and 40 responses respectively
matched the reference. Other GPU workloads overlapped these traces.
Compare within each run and measure HTTP throughput separately.

## Keep the packed Qwen4 mixer gates in the block

In the default Exuo Tensor Core path, each block owns 16 channels from
all four heads. Compute the four 16-by-8 gate tiles in separate warps
and retain them in 2,560 bytes of shared memory. The extra eight floats
between token pairs spread the four groups of eight lanes across the
banks. All threads reach the barrier, including those outside a partial
batch. Only live rows enter the ordered FP32 sum. Keep the two grids for
an explicitly matched offline tile profile. The ordinary BF16 path also
keeps its existing arithmetic.

CFLLM `8dd01c8` fuses projection and reduction. `5b93004` starts the four
stream reads before the matrix products. Both versions keep the packed
weights and 16 ordered MMA steps. In the 48-token greedy Exuo completion
of `def fibonacci(n):`, 400 eight-row and 160 four-row mixer calls remove
560 launches from the decode. The grid count falls from 5,855 to 5,295.
The 8,192 intermediate FP32 gates per token previously required 120 MiB
of stores and 120 MiB of loads in total. These are logical bytes. Cache
hits affect the traffic seen by memory controllers.

On Thor, compare the span from the start of the packed up projection
through the end of the four-way reduction. For the fused version time
the single kernel. In a one-worker Nsight Systems run, rotate the four
variants forward then backward. After two warmups use the first six
complete decodes per variant. Match the 560 positions after the prompt
peak and sum the median spans at each position. All 36 responses agreed.

| Mixer | Time per decode, ms |
| --- | ---: |
| Two grids | 15.82 |
| Fused, loop over heads | 12.59 |
| Fused, unrolled sum | 12.72 |
| Fused, unrolled sum and early input loads | 12.22 |

Run `tools/thor-codegen.py` after building. For sm_110 the early-load
kernel used 40 registers with CFabric and 42 with the offline NVCC
adapter. Both emitted 16 HMMA instructions and no spills. Run
`make check-qwen4-cuda` with fractional gates as well as saturated gates.
The former expose wrong head or token selection even when the final
logits would have picked the same token.

For the [server pairs](../thor-mixer-pairs.csv) keep both paths in one
process, switching only at request boundaries. Use one client with the
Exuo TOML, full target head and the same prompt. Drop eight warmups per
run. With A for separate grids and B for fusion, the first four-worker
run repeated BAAB ABBA and the second repeated ABBA BAAB. Across 40
adjacent pairs the two decode medians were 120.05 and 125.70 tokens/s,
but B won only 20 pairs. The median paired difference was +0.03 tokens/s.
A single-worker repeat under heavy GPU contention won 10/24 pairs.
All 152 completions matched. The kernel savings are measurable, while
a consistent end-to-end gain still needs an isolated GPU run.

## Test SiLU rounding after the residual additions

The PLE convolution produces small FP32 values on the Exuo checkpoint.
CFLLM `7511450` evaluates SiLU through degree eight in FP64 for
`|z| <= 1/8`. Include both residual additions before testing the error
interval. If its endpoints round to different FP32 values, or the input
is outside that range, use the original double exponential. Rounding
SiLU alone can lose low bits that survive cancellation in the final sum.

On Thor, run `make -s bench-ple` with CFabric `157319ae7`. Each trial
checks the complete arrays byte for byte and alternates evaluation order.
The [raw timings](../thor-ple.csv) include four warmups per shape. Across
the next 32 pairs of eight rows (65,536 channels), the CPU medians were

| Inputs | Original, µs | Guarded, µs | Guarded wins |
| --- | ---: | ---: | ---: |
| Within 1/8 | 646.31 | 412.85 | 32/32 |
| Magnitudes from 0.25 to 2.25 | 645.17 | 608.16 | 32/32 |
| Residual cancels SiLU | 645.20 | 931.32 | 0/32 |

Check the fallback rate again for each checkpoint. With four concurrent
clients running the 12 worker benchmark prompts twice, 15,620,208 of
15,679,488 updates after warmup skipped the exponential. Every FP32
result agreed with the original and all 24 greedy completions matched.

For the server comparison use `etc/qwen4-exuo.toml`, one client and 48
greedy tokens after `def fibonacci(n):`. Switch the update at request
boundaries in ABBA BAAB order. Under Nsight Systems with one worker, sum
the seven gaps from the end of the PLE split projection to the start of
the next mixer. After two warmups per variant, the median fell from
9.11 to 6.95 ms in 14 complete pairs, with 13 wins. These intervals also
include normalization, dispatch and scheduling delays.

The [unprofiled runs](../thor-ple-pairs.csv) matched all 192 responses.
Drop eight warmups per run. Other GPU jobs overlapped the first two
four-worker runs. On the quieter third run median decode went from
138.97 to 138.68 tokens/s with 9/20 paired wins. With one worker it
went from 122.86 to 122.31 with 10/20 wins. The CPU saving alone
does not establish an end-to-end throughput gain.

## Measure expert ordering through the final mix

On the same prompt, compare the interval from the end of the preceding
projection to the end of `cf_expertmix`. Include the grouping work and
both NVFP4 projections. Rotate six variants forward and backward on one
worker. All 60 responses agreed. Use complete decodes two through nine
per variant, take the median at each of 280 positions and sum those
medians. Each decode had 7,796 expert groups.

| Group order | Total span, ms |
| --- | ---: |
| First occurrence | 106.59 |
| Ascending expert ID | 107.28 |
| Largest groups first | 106.70 |
| Smallest groups first | 108.86 |
| Descending expert ID | 107.88 |
| Move overflow toward the first group | 106.45 |

Keep first occurrence order. The small gain from moving overflow groups
did not carry through to median decode time, which rose from 353.00 to
354.89 ms.

## Separate the PLE convolution from the ring update

On Thor the host PLE work between the eight-row key/value projection
and the next mixer accounted for about 4.86 ms summed over five median
gaps per 48-token Exuo decode. The normalized key has already contributed
to the gate at that point. CFLLM `368eb2e` reuses each dead 2,048-float
key slice for the four-tap convolution. Read the history before replacing
the oldest row. Keep the FP32 accumulation order and the double-precision
exponential. CFabric `06e2459c9` on ARM64 unrolls the isolated inner
loop four times with one multiply and three fused multiply-adds per
channel. The exponential call is outside that loop.

Time the CPU work after projection, including normalization and the ring
update. Use synthetic FP32 keys, values, streams and filters with fixed
BF16 norm weights. Copy identical inputs before each timed pair, alternate
order, vary the start slot modulo nine and compare the entire ring and
streams byte for byte. Across 61 pairs after five warmups, median time
fell from 456.84 to 422.16 µs for four rows and 919.29 to 849.01 µs for
eight. Both sizes won 61/61 pairs. These timings exclude the projection
and the rest of the model.

The four heads and three history residue classes also yield 12 independent
jobs. Dispatching them to the eight CPU lanes gave inconsistent results
under load. Across two server runs the median host PLE time per request
changed from 6.19 to 7.12 ms and from 6.12 to 4.83 ms. Keep the local
loop to avoid a worker barrier on each tile.

## Choose CUDA launch arguments per kernel

The driver copies CFabric `--gpu-inline-args` slots at launch. A local
array can die as soon as the call returns. Keep every referenced buffer
alive through its last stream consumer, including route lists and grouped
projection descriptors. With the pointer ABI the slot array itself must
also survive. CFLLM `7f25b04` removes 96 bytes of retained packed QKV
and Z arguments and 56 bytes of convolution arguments per attention
workspace. The packed output rows still require the same stream ordering.

Use separate clean build directories when comparing revisions across
this ABI change. Reverting the host and Makefile in a copy of the newer
build left eight by-value PTX files in place. The pointer-only server
then failed warmup with CUDA error 700. A fresh build of the same
control passed. Check for `cf_args[` in the generated PTX before timing
a pointer-only control. There should be no matches.

The [Thor comparison](../thor-inline-args.csv) pairs PTX from CFabric
`2742a41ad` with and without inline arguments in one Exuo server.
For `def fibonacci(n):`, retain the middle 16 of 24 greedy completions
of 48 tokens on one worker. Identify each variant by the kernel name.
After the prompt peak, match the 5,855 grids through final replay, take
the median at each position across eight requests per variant, then sum
by kernel. The last columns count registers, spill stores in bytes,
non-NOP instructions and global loads in offline sm_110 SASS.
These static counts can fall even when runtime rises. Attention dropped
from 48 to 40 registers but rose from 1.30 to 2.32 ms. Grouped expert
gate/up saved 0.85 ms while grouped down cost an extra 2.36 ms.

Pass values for packed and split projections, grouped gate/up, mixer
residual and reduction, wide mixer down and DeltaNet convolution.
In a separate four-worker server, alternate eight-request sequences
ABBA BAAB, discard the first sequence and pair neighbors. Median
decode rose from 135.87 to 137.96 tokens/s with 14/20 wins. HTTP
rose from 125.20 to 126.89 with 15/20 wins. All 48 responses matched.
Other jobs shared the GPU. Use paired runs to distinguish smaller wins
from clock and load changes.

## Save the final DeltaNet state for wide verification only

CFLLM `753f5a9` writes the final state straight from the registers
into a worker buffer for five to eight rows. On a full commit, exchange
that buffer with the request. A rejection replays the accepted prefix
from the original state, including the anchor. For up to four rows,
commit the anchor in place. A first-token rejection then needs no replay.
In 28 greedy Exuo completions, 101 of 284 four-row tiles stopped at the
anchor and 41 committed all four. Among 107 eight-row tiles, only five
stopped at the anchor and 37 committed all eight.

One worker needs 62.81 MiB for 30 spare matrices and histories on the
first wide tile. The replay record grows by up to 1.64 MiB per worker.
If no spare is available, retain the in-place anchor. Test a prefix
clone after a full exchange and check the next verification with the
original request released. Run `make check-qwen4-verify check-qwen4-tiles
check-qwen4-mtp` to cover serial parity and the two-row MTP path.

The [Nsight Systems replay](../thor-delta-exchange.csv) uses 30 layers
of synthetic QKV, filters, rates, decay and gates per sample. Sum the
CUDA convolution, recurrence, gate and any replay kernels. Rotate and
reverse four variants. Check gated outputs and the entire committed
state byte for byte during the two warmup rounds. Median milliseconds
over the next twelve rounds on Thor follow.

| Rows committed | Original | Write anchor and final | Exchange on wide tiles | Always exchange on a full match |
| --- | ---: | ---: | ---: | ---: |
| 8 of 8 | 2.542 | 2.205 | 1.899 | 1.982 |
| 7 of 8 | 2.685 | 2.800 | 2.479 | 2.555 |
| 4 of 4 | 1.829 | 1.730 | 1.769 | 1.402 |
| 1 of 4 | 1.266 | 1.146 | 1.188 | 2.028 |

With CFabric `aba8e9fd9`, `tools/thor-codegen.py` reports 56 registers
and no spills for both the CFabric and NVCC recurrence kernels. Their
non-NOP counts are 449 and 375. For convolution they are 223 and 710.
The offline adapters must include the final-state pointer, even for
normal decoding where it is null.

The [four-worker server runs](../thor-delta-server.csv) use the default
Exuo TOML, one client, the 48-token Fibonacci completion and eight
warmups per run. All 64 completed requests matched, including 40 of 45
proposals accepted in seven tiles. In separate processes median decode
went from 131.77 to 132.25 tok/s. A test server with both kernels
resident alternated ABBA and BAAB. In eight measured pairs, verification
medians were 324.85 and 320.85 ms. Decode medians were 131.06 and
132.98 tok/s, with four wins each. The full-tile GPU saving repeated
in every measured microbenchmark round. Server timing remains noisy.
This benchmark excludes an interrupted comparison that reported CUDA
error 700 on the original path. The CSV contains the complete repeat.

## Check the expert grid against the actual route mix

On a 280-launch Exuo trace, packing four slots per group left 7,796
groups across 7,391 distinct layer, tile and expert combinations.
Only 405 matrix reads per projection could be avoided by lifting the
four-slot limit. Include the register cost of extra active rows.

The [grid and register sweeps](../thor-expert-grid.csv) replayed those
routes with 512 rotating synthetic weight sets. Alternate forward and
reverse order, rotating the first variant. Check output bytes during
two warmups and drop those rounds. Over ten sweeps, 64-thread gate/up
blocks won five times against 128 threads. For down they won six times.
Larger blocks lost every time. For grouped down, all tested PTX register
limits from 56 through 80 lost to the unrestricted kernel in all twelve
sweeps. Keep the 128-thread grids and leave register selection to the JIT.

## Measure the accepted prefix when rescoring DFlash candidates

At 403 draft starts across the twelve worker prompts and the sixteen
additional prompts in the [schedule comparison](../thor-verify-schedule.csv),
keep the captured top 16 candidates for each position. Reconstruct the
16 by 16 transition scores from the hidden projection and both BF16
codebooks. Compare each path with the next target IDs up to the first
disagreement. Count matches only where the target answer is available.
Rescoring with the original greedy rule reproduced the measured prefix
lengths. Omitting the predecessor correction lost 78 matching positions.

Adding the best next-step conditional log probability to each candidate
lost 24 matching positions. Maximizing the sum of conditional log
probabilities over the whole block lost 16. Even a quarter of the
one-step lookahead gained two positions on the twelve worker prompts
and lost four on the other sixteen. These are fixed-start comparisons.
A live decoder also changes its next draft start when it accepts more
tokens. Keep the greedy predecessor correction.

The original instrumented server stopped with CUDA error 719 during
prompt 26. Recapture the final three requests from a fresh process.
All 28 completions on the new four-worker server matched those references.

## Rank DFlash slices before reading the logits

Each 512-token slice has a distinct winner. A slice below the first
16 peaks cannot contribute to the global top 16. Visit the strongest
slices first and stop when the next peak cannot enter the list. When
scores tie, compare the original compact row IDs, even across slices.
CUDA already rejects invalid scores in the peak reduction. Keep the
validity check on the CPU path, which receives no peaks.

The [Thor CPU replay](../thor-draft-cpu.csv) compares variant 0 with
variant 1 in ABBA order. Each column is a separate experiment. Discard
the first four rounds, then take the median of 16 rounds per variant.
CFLLM `89f0671` reduced host selection from 11.21 to 5.85 µs per CUDA
logit row. Without peaks the full scan took 57.94 and 57.11 µs.
Replay 426 rows of 32,662 scores from the first five prompts in
`tests/data/bench-qwen4.jsonl` three times per round. All top-16 IDs
and scores matched. Seven rows save about 37 µs per full draft.

For greedy tile sizing, survival can only decrease. Stop once it falls
below the threshold or after four predictions. On 158 captured sets
of corrected scores repeated 400 times per round, the seven-position
estimator took 1,035 ns and the shortcut in `de89a50` took 432 ns.
Both used CFabric `9a1b77da2`. The last column isolates that compiler
change on the four-position loop of a three-width prototype. ARM64
`fcmp` feeds `fcsel` directly, removing a `cset` and an integer compare.
Time fell from 521 to 433 ns. These savings overlap.

## Check the remaining budget on the full Exuo server

The [four-worker replay](../thor-draft-server.csv) uses the selection
and width changes above, one HTTP client, `etc/qwen4-exuo.toml`, and
20 greedy 48-token completions of `def fibonacci(n):` per run. All 60
matched, with 40 of 45 proposals accepted in seven tiles. Discard eight
warmups per run. Run 1 overlapped Gemma work and included a 16.3 s
verification. Keep that run separate when estimating throughput.

In runs 2 and 3, sample processes with more than 3,000,000 KiB resident
every 200 ms. The other model process disappeared before the measured
window each time. This check can miss short or small jobs. Median decode
rates were 133.15 and 132.65 tok/s, with 122.88 and 122.34 tok/s over
HTTP. The pooled median was 320.95 ms for verification and 33.65 ms
for drafting. The CPU changes alone cannot explain differences between
runs. For 47 decode tokens at 150 tok/s the whole budget is 313.33 ms.
Even a free draft would leave verification over budget. Target about
40 ms of savings across the seven passes.

## Count the extra passes after a short verification tile

The [cloned-state test](../thor-verify-widths.csv) checks two, three
and four rows from each of 30 identical starting points on Thor. Rotate
and reverse the order. Exclude cloning. The medians were 29.89, 32.76
and 37.92 ms. Three rows beat four on 23 of 30 states. A successful
three-row pass can leave five rows including the target bonus.

In the [one-worker server comparison](../thor-verify-schedule.csv),
the short policy used three rows for packed targets when predicted
survival through three proposals fell below 0.3. Keep the eight-row
decision unchanged. Alternate request pairs AB and BA with a 48-token
limit, 142,742 target rows and 32,662 draft rows. All outputs matched.
On 16 additional prompts the change reduced target rows from 1,216 to
1,117 but increased passes from 244 to 246. Each policy won eight HTTP
pairs. The twelve indexed prompts from `tests/data/bench-qwen4.jsonl`
went from 173 to 177 passes. Other GPU jobs overlapped both runs.
Keep the four/eight-row policy until full requests show a repeatable gain.

## Measure uniform PTX branches after assembly

For grouped NVFP4 gate/up on Thor, the first three slot branches depend
on a route shared by the warp. Marking those branches uniform in an
offline PTX copy reduced non-NOP instructions from 1,315 to 1,003 and
removed 40 static `WARPSYNC` instructions. Both versions used 64
registers without spills in `ptxas -arch=sm_110a`. Check the generated
SASS with `nvdisasm`. Never assume uniformity for a lane-dependent branch.

The [Nsight Systems replay](../thor-expert-branches.csv) sums kernel
time for 7,796 groups in 280 launches with recorded Exuo routes and
512 rotating synthetic weight sets. Compare all output bytes in two
warmups and discard those rounds. Over eight measured rounds the
original took a median 119.33 ms, uniform branches 120.46 ms and
warp ballots 118.76 ms. Loading weights early with uniform branches
took 138.59 ms. The GPU was shared. Keep the original kernel until the
smaller instruction count yields a repeatable runtime improvement.

## Compare the startup thread with a serving thread on the same core

With serial HTTP requests on Thor, one out of every four greedy completions
was often slow. Identify the serving thread before attributing the delay
to the GPU. Use a single client and compare adjacent requests in one
process. Record the thread ID and CPU at both ends of each request.

In the [thread trace](../thor-worker-cpu.csv) use the Exuo TOML with two
workers, the prompt `def fibonacci(n):` and 48 greedy output tokens. After
eight warmups, restrict both workers to CPU 6 for this diagnostic. Every
request started and ended on that CPU. Each pair used the same target,
draft and CUDA context. The serving thread beat the startup thread in
31 of 32 pairs across two runs. Other GPU jobs affected both runs.

| Run | Startup median, tok/s | Serving median, tok/s | Median paired gain, tok/s |
| --- | ---: | ---: | ---: |
| 1 | 123.09 | 138.63 | 12.52 |
| 2 | 109.86 | 128.54 | 19.54 |

A nonblocking CUDA stream alone won 8 of 20 pairs. On the startup
thread, independently switching between the original and a second CPU
decoder or CUDA allocation gave four medians within 1.6 tokens/s.
These controls do not establish which part of thread setup caused the
difference. Keep CPU affinity unchanged in production.

CFLLM `f25a6ae` hands the startup workspace to a serving thread after
optional warmup. Each serving thread activates the primary context and
uses its own per-thread stream. The decoder, spare recurrent state and
CUDA scratch travel together. No second workspace or request-time lock
is needed for the transfer. With four workers and ordinary scheduling,
the four medians were between 139.26 and 140.19 tokens/s in the last
48-request trace above, again excluding eight warmups.

For the [server runs](../thor-worker-handoff.csv), build CFLLM `2fa945b`
with and without the handoff. Use `./cfllm -j 4 etc/qwen4-exuo.toml`
or `-j 1` with the same prompt and client. Drop the first eight requests
of each process. The changed server matched all 48 responses in each
configuration, with median decode rates of 140.26 and 142.70 tokens/s,
respectively. It also matched all 24 outputs in two rounds of the
[four-client benchmark](../qwen4-thor.md#concurrent-request-workers).

In the original four-worker run (`oldstart`), CUDA reported an illegal
address during synchronization on request 44. The table retains all 43
completed requests. A repeat (`oldstart2`) matched all 48 responses under
heavier GPU load. The cause remains unknown. Comparing requests
9 through 43 of that run and `newstart`, the fourth slowest decode rose
from 121.66 to 138.75 tokens/s. The median changed from 139.98 to 140.38.
Dividing the 1,680 tokens by total decode time gives 135.76 and 140.28
tokens/s. These are separate runs with variable GPU load. Use the
same-core pairs above to isolate the worker difference.

The original single-worker runs (`oldone` and `oldone2`) overlapped
other GPU jobs and had decode medians of 84.99 and 24.73 tokens/s.
Neither run provides a comparable baseline for the 142.70 result.
For a cold workspace, repeat with `--no-warmup`. All 20 responses in
that four-worker check matched the greedy reference.

## Balance the kernel comparison across HTTP workers

With four workers and serial clients, repeating ABBA can assign each
worker the same variant every time. Log a worker ID for each request.
Alternate ABBA and BAAB within the same process, then check the counts
for each worker. For a kernel-only comparison, use one worker first.

The [unmodified Exuo server](../thor-worker-cycle.csv) at four workers
handled 20 greedy 48-token completions of `def fibonacci(n):`. All text
matched. After eight warmups the median was 128.73 decode tok/s and
118.37 HTTP tok/s. Requests 8, 12 and 16 had a median of 114.20 decode
tok/s against 129.07 for the other nine. None had a major page fault.
A fixed ABBA sequence would put all three slow positions on A. This
pattern alone cannot establish why those positions were slower.

## Price the first and last verifier tiles together

The [one-worker Thor trace](../thor-decode-budget.csv) uses the same
prompt and the full 142,742-row target. Use zero-based requests 2–7
after two warmups. Another GPU job overlapped request 8 onward. Keep
all 11 complete windows in the CSV. Split each at the seven replay
kernels, including inter-block gaps in the following block. Each window
has 5,859 kernels after the prompt peak reduction. The host, wait tail
and post-launch columns cover only matched same-thread relaunch gaps.

The median span was 360.19 ms, with 328.10 ms executing kernels and
31.79 ms between them. The 47 decode tokens have 313.33 ms at 150 tok/s.
Host wait tails accounted for 0.60 ms. Expert gate/up took 65.17 ms,
expert down 31.63 ms, joined QKVZ 44.11 ms and the target head 23.56 ms.
These medians are independent.

Each completion accepted 40 of 45 proposals. The first and last
verifier tiles had four rows each and the middle five had eight.
Four-row blocks took a median 41.53 ms and eight-row blocks 55.77 ms.
If a better draft can replace two short blocks with one full block,
that suggests about 27 ms of savings. This is a budget estimate.
Widening a tile alone cannot fix an incorrect proposal. Check first
mismatch positions across prompts before changing the draft policy.

## Pair mixer channels only when both token groups are active

On Thor, CFLLM `851f850` halves the grid from 520 to 260 blocks for
the 256 × 8,192 down projection and four injection outputs. Each block
computes two channels over up to four tokens with 4 KiB of shared
partials. One barrier joins the same four pair sums in the original
order. Guard token loads before the barrier, then skip the stores for
inactive warps. Apply SiLU only to the down projection. Use the original
grid for one to four rows or a four-byte shift of the FP32 input. A
four-row prototype had mixed results with rotating weights.

Median kernel µs on 24 rotating sets of synthetic weights in the
[tail sweep](../thor-mixer-channels.csv). Each set occupies 4,259,840
bytes. Alternate forward and reverse order, rotate the first variant,
discard two rounds, then record twelve rounds in Nsight Systems. Check
the final outputs and the adjacent guard of each batch byte for byte.
`make check-qwen4-cuda` compares the mixed rows and injection outputs
against the same data shifted by one float to exercise both grids.

| Tokens | Single channel | Two channels |
|---|---:|---:|
| 5 | 53.04 / 54.43 | 41.18 / 41.95 |
| 6 | 59.28 / 61.04 | 45.20 / 44.96 |
| 7 | 63.17 / 62.56 | 46.21 / 45.82 |
| 8 | 64.67 / 63.78 | 49.25 / 46.21 |

Keep the guards even with eight tokens. In the separate guard sweep,
removing them raised register use from 40 to 48 without spilling.
With repeated weights, the guarded kernel took 36.03 / 38.88 µs
against 41.87 / 45.49 µs for the full tile. With rotating weights it
took 47.68 / 39.63 µs against 48.99 / 43.44 µs. The `unrolled_offsets`
variant spells out every offset in the load expression.

Use `tools/thor-codegen.py` for the two mixer projections, residual
update and four-way mix. On sm_110 both compilers give `hcdown8`
40 registers, one barrier, 4 KiB of shared memory and zero spills.
NVCC emits 408 non-NOP instructions and CFabric emits 533. In the
compiler sweep, the NVCC reference won for five input rows with rotating weights
at 38.10 / 39.87 µs against 40.06 / 40.19 µs. CFabric won for six
through eight rows. Eight took 46.02 / 45.76 µs with CFabric and
54.30 / 54.70 µs with NVCC. Keep assembly inspection and GPU timings
together. The toolkit is only needed for the offline comparison.

## Retime paired channels on the complete Exuo path

Compare `5d88d5e` with both `4e820da` and `851f850` kernels enabled.
A test-only selector switched PTX at request boundaries in ABBA order
without reloading weights. Use the same greedy 48-token Fibonacci
completion with 142,742 target rows, 32,662 draft rows and 40 accepted
proposals out of 45. All 58 completions matched the reference.

In the [four-worker server](../thor-paired-server.csv), both versions
won seven of 14 adjacent pairs after eight warmups. Median decode was
22.88 / 22.83 tok/s. Median HTTP throughput was 19.14 / 19.01 tok/s.
This was a shared system with other active inference jobs.

The [single-worker retry](../thor-paired-decode.csv) with periodic CUDA
buffer flushing captured 17 complete 5,859-kernel windows from 22
requests. Drop four warmups and the last unpaired window. Count the
same 811 projections and 400 mixer calls in each window, excluding
unchanged grids. In six pairs the median projection sum fell from
104.59 to 97.20 ms and the mixer sum rose from 18.76 to 19.90 ms.
The median combined time fell from 122.76 to 117.10 ms, winning four
pairs. Gaps between kernels took 2,839 / 2,867 ms. This run cannot
establish an end-to-end speedup. Repeat on an idle device before
using the kernel results to estimate throughput.

## Share FP32 loads across two BF16 output channels

For eight tokens on Thor, give each warp four tokens and two adjacent
outputs. Use the same FP32 pair twice and preserve the eight accumulators
and reduction order of each dot product. In CFLLM `4e820da`, 16 blocks
of 128 threads cover 128 outputs. The next 16 reuse those weights for
the other four tokens. Keep the original kernel on misaligned inputs,
odd matrix boundaries and grids outside 64–12,288 outputs. A pair
must fit in the same matrix even when the total output count is even.

The [strip sweep](../thor-channel-strips.csv) rotated six prototypes
forward and backward on one CUDA worker with the Exuo profile. The
prompt `def fibonacci(n):` produced the same 48 tokens and 40 accepted
proposals out of 45 in all 66 completions. Discard the first 12 and
use only complete 5,859-kernel windows from the prompt peak through
the seventh replay. Across 52 windows the median sum of eight-token
projection times was 97.40 ms originally, 93.08 / 91.50 / 91.62 /
103.33 ms at widths 64 / 128 / 256 / 512 and 96.54 ms for two passes
over the inputs with all eight tokens. At width 128 the target head
rose from 18.41 to 19.10 ms. Leave that head on the original path.

These are median kernel µs in two [Nsight runs](../thor-channel-reuse.csv)
on repeated synthetic weights. Rotate and reverse variants, discard two
warmups and keep 16 rounds of 3–10 launches. Compare the first batch
with the original outputs byte for byte and guard the output tail.
The old path used one output per warp with four tokens on the first
two shapes and all eight tokens elsewhere.

| Outputs × inputs | Old path | Paired outputs | NVCC adapter |
|---|---:|---:|---:|
| 2,048 × 4,096 | 103.5 / 121.3 | 98.0 / 103.0 | 210.1 / 230.1 |
| 2,048 × 6,144 | 167.4 / 170.2 | 149.0 / 151.1 | 327.3 / 334.3 |
| 12,288 × 2,048 | 298.2 / 296.5 | 288.0 / 286.2 | 599.8 / 604.5 |
| 9,344 × 2,048 | 234.7 / 227.6 | 218.7 / 216.5 | 502.0 / 458.7 |
| 2,048 × 512 | 17.5 / 18.0 | 15.1 / 15.5 | 18.5 / 21.7 |
| 1,280 × 2,048 | 37.2 / 37.3 | 30.0 / 28.2 | 61.3 / 54.4 |

Inspect the final assembly with `tools/thor-codegen.py`. The CFabric
and NVCC versions use 128 and 96 registers respectively. Both have
64 FFMA, 40 shuffles and zero spill bytes. Capping the CFabric kernel
at 112 registers slowed all six shapes. Even a wide induction variable
variant with no spills at 96 registers took 276 / 293 µs at 2,048 × 6,144.
Measure the final schedule before choosing a register limit.

## Separate host work from queued CUDA work

Run `tools/thor-waits.py TRACE.sqlite --waits` on a single-worker
trace. Match a stream wait to the last submitted grid and the next
launch on the same thread. Clip the intervals to the gap between GPU
kernels because both calls can overlap execution. Time after launch
return includes scheduling and any device work outside this trace.

Two 48-token Exuo windows had 643 such gaps each. The wait tails took
0.67 / 0.66 ms, host work 11.07 / 11.60 ms and launch calls 1.95 /
2.02 ms. Time after launch return jumped from 13.97 to 1,611.08 ms.
A trace of this process alone cannot identify what occupied the device.
Check other loads before spending time removing host locks.

On a shared Thor, the [four-worker comparison](../thor-channel-pairs.csv)
alternated the old and paired projection paths in ABBA then BAAB order.
Each server handled 36 serial requests. All outputs matched. Drop eight
warmups per server. Paired outputs won 17 of 28 decode pairs and 14 of
28 HTTP pairs. The two servers saw very different loads. Repeat under
stable conditions before extrapolating kernel savings to request rates.

## Reuse a query load across four compressed keys

CFLLM `4bacf5e` scores four adjacent keys per warp in `qscore16` and
`qscoretile`. Each 128-thread block covers 16 groups. Load the keys
once before the row loop. At a partial block clamp unused key reads to
the last valid key. Skip a query when the whole block is outside its
prefix, then guard each store against that query's own limit. Preserve
the half-warp ARM64 reduction order for the shorter sparse prefixes.
The single-row Chapel path for long prefixes keeps its original grid.

Moving only the [write mask](../thor-index-blocks.csv) out of the
reduction removed WARPSYNC instructions but wasted work on uneven
prefixes. With eight rows increasing from 4,096 to 32,768 groups,
one trial took 227 µs originally, 363 µs with a store mask and 225 µs
with a block skip as well. Computing [four keys independently](../thor-index-keys.csv)
still loaded query elements four times. Save each element in a scalar
and feed all four dot products before advancing.

These are median kernel times in microseconds from two
[query reuse traces](../thor-index-reuse.csv). Each group represents
four tokens. The input lengths below are the last row's limits.

| Lanes per head | Rows | Groups | Original | Two keys | Four keys |
|---|---:|---:|---:|---:|---:|
| 16 | 1 | 4,096 | 11.6 / 20.9 | 8.1 / 17.4 | 6.4 / 15.6 |
| 16 | 8 | 4,096 | 55.2 / 62.8 | 37.2 / 45.8 | 28.0 / 36.0 |
| 32 | 2 | 32,768 | 111.4 / 111.5 | 86.9 / 87.7 | 88.2 / 90.7 |
| 32 | 8 | 32,768 | 370.8 / 370.5 | 288.2 / 288.4 | 279.4 / 279.3 |

Use Nsight Systems with repeated synthetic inputs. Rotate the original
and two candidates, then reverse each round. Discard two warmups and
measure twelve rounds. Check the last result of each batch against
the original bytes, including untouched padding. The two-key variant
won the two-row 32,768-group case. Four keys won every measured shape
against the original in both runs. The 16-lane trial at 16,384 groups
probes the upper boundary directly. Production switches to the
32-lane tree at that length. Use `make check-qwen4-cuda` to compare
against the CPU and single-query reductions, including partial blocks.

## Tune route selection and stripe iteration together on Thor

The native grouped down projection writes four channels per warp.
Each route spans 512 warps, so a four-warp block always sees one
route. Compute the route from the block's first warp and count stripes
from zero with a 32-bit counter. Add the lane at each use. This keeps
the accumulation order and lets the compiler see both the uniform
slot branches and the uniform loop bounds. On sm_110a the offline
assembly fell from 72 registers to 64, 2,021 non-NOP instructions to
1,406 and 80 WARPSYNC instructions to zero. Neither version spilled.

The [down replay](../thor-down-replay.csv) used 1,920 saved Exuo
router rows at 82% mass, with 7,796 groups in 280 launches per sweep.
Use 512 synthetic weight and scale pairs, distinct inputs per slot
and one stream wait after all launches. Rotate six variants and reverse
each round's order before advancing the rotation. Check all outputs
byte for byte in the two warmup rounds. Median times in milliseconds
over the next 18 rounds were as follows.

| Route and counter | Run 1 | Run 2 |
|---|---:|---:|
| Original | 38.89 | 37.88 |
| Counter only | 37.74 | 36.99 |
| Block only | 39.31 | 37.94 |
| Block and counter | 35.12 | 33.54 |
| Block dimension and counter | 33.72 | 33.43 |
| Local channel and counter | 34.42 | 33.18 |

Use the block dimension for the shipped variant. It won all 36
comparisons against the original. The fixed block variant divides
the block index by 128. The local variant also computes the channel
from the block modulo 128 and the warp within that block.

Check [real expert routes](../thor-expert-blocks.csv) before applying
the same change to gate/up. Two Nsight Systems trials each alternated
five variants in forward and reverse order for 74 Fibonacci requests.
Skip ten warmups and incomplete windows. All responses matched, with
40 of 45 proposals accepted. Changing the route alone slowed gate/up
from 63.00 to 71.60 ms even though it removed 40 WARPSYNC instructions.
The local variants also lost, including the 32-bit gate/up index.
Leave gate/up unchanged. In the down-only trial the original and
shipped down medians were 39.41 and 32.48 ms. Paging affected this
trial. Even the unchanged gate/up medians varied by 13 ms between
those two groups. Use the paired replay to estimate the kernel gain.

## Expose shared loop bounds in split attention

On Thor each 128-thread block processes four of the 16 heads in one
query and split. Derive the split from the first warp in the block.
Keep the global warp index for the head and the partial output. This
works while the block contains whole warps and its warp count divides
16. Recheck that invariant before changing the launch geometry.

Run `python3 tools/thor-codegen.py` after building. In the CFabric
attention kernel, static WARPSYNC instructions fell from five to zero
and non-NOP instructions from 243 to 207. Both used 48 registers and
had zero spills. The NVCC adapter for the same source produced five
WARPSYNC instructions and 240 non-NOP instructions. Check actual GPU
time even when the instruction count falls.

The [Nsight Systems trials](../thor-attention-blocks.csv) alternated
the original warp index, a fixed four warps per block and the shipped
block dimension calculation. Each round rotated the order and reversed
it, with 12 queued attention and merge pairs per batch. Discard two
rounds and take medians over 20 rounds. Compare each batch's final
output byte for byte with the original kernel. The last query sees
the listed length. Sparse lists select every 37th key modulo 4,091.

At eight rows and 2,048 dense positions, the first two traces measured
794 and 804 µs for attention, falling to 567 and 565 µs. At 2,049
sparse positions the corresponding times were 775 and 847 µs, falling
to 525 and 598 µs. A busier third run gave 1,112 to 772 µs dense and
1,418 to 1,098 µs sparse. Merge times are separate. These repeated inputs
measure kernel time on a shared device. Full requests also pay for
index selection, projections and the other layers.

## Check both request orders and count page faults

The [paired trials](../thor-kernel-pairs.csv) switched the attention
and native grouped down kernels together at request entry. A used
the original PTX from `786b539`. B used `c2ab332` and `e8c487a`.
Each server loaded both versions with the same compiler, workers and
weights. Use one client on four workers, the Exuo TOML, all 142,742
target rows and 32,662 draft rows. All 196 completed greedy Fibonacci
requests matched the reference text and accepted 40 of 45 proposals
in seven blocks. Skip the first eight requests per server. Rates are
medians in tokens/s. Faults count major process faults during requests.

| Run and order | Pairs | Faults A / B | Decode A / B | HTTP A / B | B wins decode / HTTP |
|---|---:|---:|---:|---:|---:|
| 1 ABBA | 24 | 515 / 303 | 101.51 / 84.14 | 91.28 / 71.39 | 16 / 15 |
| 1 BAAB | 24 | 420 / 382 | 68.06 / 50.49 | 52.35 / 43.04 | 12 / 12 |
| 2 ABBA | 24 | 0 / 0 | 112.70 / 120.26 | 101.77 / 111.23 | 20 / 20 |
| 2 BAAB | 10 | 0 / 14 | 23.14 / 19.41 | 21.23 / 16.98 | 1 / 1 |

Other inference and training jobs shared the system. The last run
stopped after request 28 took 27.69 seconds. Keep those complete pairs.
Across the 82 pairs B won 49 on decode and 48 over HTTP. Median decode
rose from 90.99 to 93.64 tokens/s while pooled HTTP fell from 34.36
to 32.65 tokens/s. A fault-free process can still contend for GPU time
and memory bandwidth. Repeat both orders with an idle device before
attributing the size of any server gain to these kernels.

## Queue target rotary work while the CPU updates the attention index

Separate time waiting for the GPU from time the GPU spends idle.
In a warm Exuo trace, 644 matched stream waits covered 337.29 ms of
a 380.86 ms decode. Only 0.62 ms of those waits came after the last
kernel finished. Look at the interval from the preceding projection
to the next consumer, including any kernels inserted between them.

CFLLM `13ca9d9` projects keys into their final KV rows. On the ARM64
CUDA path with persistent launch records, queue `qrope` before pooling
and selecting index rows. It normalizes 16 queries and two keys per
token and rotates the first 32 pairs of each. Keep the 256 query gate
values untouched. Preserve the ARM64 order of the eight energy sums,
the FP32 square root and the fused products. The host angle ring spans
the current tile and the preceding compression group. Keep that ring,
the Q and K storage and the launch arguments live until the stream drains.
The first tile and KV-only MTP append still use host normalization.

For the [layer intervals](../thor-layer-gaps.csv), profile a one-worker
server with Nsight Systems. Switch implementations per request in
forward then reverse order. Discard the first six requests and incomplete
trace windows. Start after the prompt peak reduction and end at the
seventh replay. All 78 greedy Fibonacci completions matched, with 40 of
45 proposals accepted. The Q/K interval sums all 70 projection-to-attention
intervals in each decode, including `qrope` itself. Values are medians.

| Normalization | Samples | Grids | Stream waits | Q/K interval, ms | Decode span, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Host | 23 | 5,789 | 644 | 5.81 | 398.50 |
| GPU after index update | 24 | 5,859 | 644 | 3.50 | 392.16 |
| GPU before index update | 24 | 5,859 | 644 | 2.61 | 390.76 |

Use the Q/K interval to attribute the change. Expert routing and device
time also varied between requests. A separate [block size repeat](../thor-warps.csv)
kept dense projections fixed and alternated grouped expert grids in
ABBA order. After eight warmups, 64 threads took 104.43 ms for both
expert kernels and 128 took 103.81 ms. Keep 128 threads. The smaller
blocks had looked faster when all projection grids changed together.

## Cache the router cutoff and hoist the PLE history rows

CFLLM `8a5716b` sorts the first eight experts, then only inserts a
strict improvement over the last retained score. Refresh the cutoff
after each insertion so ties still favor earlier IDs. [Replay timings](../thor-route-replay.csv)
use the 1,920 score rows from seven Exuo verification passes with 82%
routing. Alternate the order of four variants over 52 sweeps and drop
the first four. Original selection took 2.00 ms per decode, a cutoff
inside one loop took 1.78 ms, separate initialization and scan loops
took 1.67 ms and the shared insertion helper took 1.73 ms. All selected
IDs and weights agreed byte for byte. Test every width from 8 to 256
against a full sort, including ties.

The original ARM64 PLE convolution recalculated three modulo-nine row
indices for every channel. CFLLM `2147d82` resolves those pointers once
per token and exposes the contiguous value row to CFabric `f98817d9f`.
The compiler emits two four-lane FP32 multiplies per gate loop iteration
without loading the destination. Retain the scalar tail and guard
forward overlap. In the PLE trial in the layer intervals above, median
time from key and value projection to the next mixer fell from 6.02 to
5.76 ms over 17 and 18 complete warm decodes. A separate convolution
helper measured 5.73 ms. All 64 completions matched.

For the [paired server trial](../thor-layer-pairs.csv), use one client
on a four-worker Exuo server with all 142,742 target rows. A temporary
build switched between the `7b0a1ca` code paths (A) and the three changes
above (B) at request entry. Both paths used the same compiler, weights
and workers. Repeat ABBA for 56 requests, restart and repeat BAAB for 56.
Skip the first eight per launch. Every 48-token Fibonacci completion
matched and accepted 40 of 45 proposals. No measured request incurred
a major process page fault.

| Order | Median decode A / B, tok/s | Median HTTP A / B, tok/s | Pooled HTTP A / B, tok/s |
| --- | ---: | ---: | ---: |
| ABBA | 108.75 / 110.86 | 95.16 / 96.96 | 94.40 / 91.92 |
| BAAB | 85.09 / 80.26 | 70.80 / 69.94 | 69.34 / 68.51 |
| Both | 100.63 / 100.13 | 86.78 / 87.68 | 79.95 / 78.51 |

Other training and inference jobs shared the machine. The new paths
won 24 of 48 decode pairs and 22 HTTP pairs. There was no consistent
end-to-end gain. An earlier two-server test encountered heavy paging
and was stopped during the four-client warmup. Keep the affected
intervals separate from server throughput when evaluating these changes.

## Choose the loop index and load policy per projection on Thor

CFabric `ccd2da924` follows a local write immediately consumed by a
read of the same slot. This lets the grouped down kernel use 32 unsigned
clamps. The offline SASS count fell from 2,093 to 2,021 instructions
excluding NOPs. CFLLM `ed9caf4` starts the native gate/up loop at zero
and adds the lane at each indexed use. The loop counter and index both
use pointer width. Gate/up fell from 1,341 to 1,315 instructions.
That version used 72 registers for down and 64 for gate/up with no spills.

Check the [index variants](../thor-stripe-trace.csv) on actual routes.
With the new compiler and the old lane-relative indices (`slot`),
gate/up took 73.37 ms and down took 33.92 ms. Making both indices
wide and the loop uniform (`wide`) took 69.23 and 35.02 ms. That
experiment favored lane-relative down even though the wide version had
only 1,913 instructions. Widening just the index (`id`), just the counter
(`offset`) or the original lane-relative index (`jonly`) missed
the gate/up gain. The [later down experiment](#tune-route-selection-and-stripe-iteration-together-on-thor)
combines a narrower uniform counter with a block-level route.

Test cache hints against the real sequence of layers. Streaming FP4
weights and FP8 scales helped on repeated synthetic groups but raised
[grouped expert time](../thor-cache-trace.csv) from 103.39 ms
(`final`) to 105.63 ms (`cache1`). The alternatives also lost.
`cache3` bypasses L1 allocation, `cache4` requests early eviction,
and `cache11` and `cache12` stream only weights or only scales.
Keep ordinary loads for experts.

For dense projections, CFLLM `aa151d5` uses CFabric `550fb5132` to
stream only packed BF16 weights. Activations use ordinary loads.
The [dense trace](../thor-dense-trace.csv) alternated the original
and compiled streaming kernels in ABBA order. All 58 completions
matched, with 40 of 45 proposals accepted in seven blocks each.
Medians below are independent, in milliseconds per decode.

| Weight loads | Samples | Four rows | Eight rows | Split eight | Three kernels | All GPU kernels | Decode span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 21 | 24.28 | 67.24 | 34.10 | 125.88 | 329.31 | 367.12 |
| Streaming | 22 | 22.82 | 63.39 | 29.65 | 116.44 | 320.49 | 358.14 |

For each trace, use a temporary one-worker Exuo server with all
variants resident. Switch per request, cycling forward then backward.
Discard the first full cycle and incomplete trace windows. Each
48-token greedy completion of `def fibonacci(n):` has 5,789 decode
grids after the prefill peak reduction. The 47 decode tokens have
313.33 ms at 150 tok/s. Even with zero gaps, the streaming run still
needs about 7 ms less device work.

Keep the current Chapel packed weight layout. A [layout trial](../thor-tiled-loads.csv)
placed four words for each lane together and replaced four 32-bit
loads with one `ld.global.v2.u64`. Both layouts were packed once
and stayed resident. Across 75 matching requests the vector version
reduced registers from 40 to 38. Median combined mixer and QKVZ time
with 128 threads moved from 56.34 to 56.04 ms. With 64 threads it
went from 56.03 to 56.12 ms and with 256 from 55.97 to 56.25 ms.
This small difference does not justify a new packing format.

For [HTTP pairs](../thor-stripe-http.csv) and [concurrent rounds](../thor-stripe-clients.csv),
hold the rest of the source at `1d9a141` with CFabric `697311bd9`
as the baseline. Compare the expert changes alone (`exp`) and with
streaming (`stream`) separately. Launch both servers with
`./cfllm -p PORT etc/qwen4-exuo.toml`, keeping four workers and
142,742 target rows. Run `tools/bench-qwen4.sh --pairs=16 PORT1 PORT2`
then `./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat 1 -p PORT1 -p PORT2 qwen4`.
Restart in reverse order and repeat. Exclude rounds 0–3 for one
client and round 0 for four clients. All texts matched.

| Run | Kernels | Median decode tok/s | Median HTTP tok/s | Pooled HTTP tok/s | Four clients pooled tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Expert | Base | 114.15 | 102.84 | 101.60 | 43.54 |
| Expert | Expert changes | 114.54 | 103.84 | 104.39 | 40.76 |
| Combined | Base | 118.65 | 107.44 | 107.42 | 73.32 |
| Combined | Expert changes and streaming | 126.44 | 114.06 | 111.64 | 76.10 |

Experts alone won 14 of 24 warm HTTP pairs. The combined build won
18 of 24, including a majority in each launch order. Compare within
each run. Other jobs shared the machine and each four-client result
has just two warm rounds.

A [single-worker repeat](../thor-stripe-vocab.csv) of the vocabulary
test below raised median Fibonacci decode from 120.85 to 135.99 tok/s
with `--vocab 8192`. It changed ten of eleven other completions and
lowered their pooled HTTP throughput from 61.36 to 58.87 tok/s.
Leave the target cap opt-in.

## Decode both NVFP4 weights and scales in registers on Thor

CFLLM `a787aeb` selects `expertgroup110` and `groupdown110` at startup
on compute capability 11.0. Keep the portable pair for other devices
and for drivers that reject the native modules. Confirm selection by
kernel name in the CUDA trace. The native kernels use CFabric
`ae3005679` to convert each E4M3 scale byte through FP16 to FP32.
Apply it to the same group of four products as before. Preserve the
odd product's rounding and the even product's fused add. Map codes
127 through 255 to NaN just as the lookup table does.

Isolate weight and scale conversion before adopting either. A temporary
server cycled portable, native weights only, both native and native
scales only, then reversed the order. Under Nsight Systems, median
grouped expert time per 48-token Fibonacci decode was 119.88, 118.66,
107.55 and 118.80 ms respectively across 9–10 complete warm requests
per path. Removing the dependent table load helped most when combined
with hardware weight unpacking.

CFabric `2d175c39c` selects half lane zero directly and recognizes
unsigned clamps when the input fits in 32 bits and the comparison and
selection constants match. The gate/up kernel gets 16 `min.u32`
instructions. The down kernel reloads the value from a local slot and
keeps the wider comparisons. Run `python3 tools/thor-codegen.py` after
building to reproduce the [offline SASS counts](../thor-native-codegen.csv).
Use `-arch=sm_110a` with the native modules. Both native kernels lost
their remaining `PRMT` instructions and neither spilled.

| Native kernel | CFabric before, instructions | CFabric after | NVCC | Registers, CFabric / NVCC |
| --- | ---: | ---: | ---: | ---: |
| Gate/up | 1,399 | 1,341 | 1,349 | 64 / 56 |
| Down | 2,137 | 2,093 | 1,861 | 72 / 72 |

These are static counts excluding NOPs. The offline NVCC adapters
failed a bytewise comparison with CFabric on synthetic inputs in both
kernels. Keep them out of inference. Use `make check-qwen4-cuda` to
compare each grouped kernel with portable serial results at all tile
widths, including every valid scale and invalid down scale.

For the [device measurements](../thor-expert-trace.csv), a temporary
one-worker server switched only the two grouped kernels per request.
Cycle portable, native, lowered, lowered, native, portable. Discard
the first cycle and incomplete requests, leaving 11, 12 and 12 samples.
Each decode starts after the prefill peak reduction and has 5,789
grids. All 43 requests returned identical text and accepted 40 of 45
proposals. Medians are in milliseconds.

| Kernels | Gate/up | Down | Both | QKVZ | All kernels | Decode span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portable | 80.54 | 39.31 | 119.81 | 44.30 | 367.32 | 406.38 |
| Native | 74.57 | 35.18 | 109.72 | 43.98 | 357.25 | 400.21 |
| Lowered | 72.85 | 34.07 | 106.89 | 43.97 | 353.30 | 395.54 |

At 150 tok/s the 47 decode tokens have 313.33 ms. Even if every gap
could be removed, this trace needs another 40 ms of device savings.

For the [single-client pairs](../thor-expert-http.csv) and
[four-client rounds](../thor-expert-clients.csv), launch two servers
with `./cfllm -p PORT etc/qwen4-exuo.toml`. Keep all 142,742 target
rows. Compare `8af2ce3` with `a787aeb` in the first run (`speed`) and
with `b44ea7b` built using CFabric `2d175c39c` in the second (`all`).
Use `tools/bench-qwen4.sh --pairs=16 PORT1 PORT2` followed by
`./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat N -p PORT1 -p PORT2 qwen4`.
Restart in reverse order and repeat. Exclude rounds zero through three
for one client and round zero for four clients. All texts matched.

| Run | N | Median decode, tok/s | Median HTTP, tok/s | HTTP wins | Pooled four clients, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 2 | 96.51 → 100.49 | 89.44 → 92.28 | 16/24 | 66.49 → 67.18 |
| Native with compiler changes | 1 | 110.14 → 114.89 | 101.50 → 104.98 | 16/24 | 72.01 → 74.41 |

Compare within each run. Clocks and competing work varied, including
offline compilation during the first run. In the second run, the
single-client HTTP median fell slightly in the first launch order and
rose in the second. Both four-client launch orders improved.

A [single-worker repeat](../thor-native-vocab.csv) of the vocabulary
test below used the final build and 82% routing. `--vocab 8192`
raised median Fibonacci decode from 113.00 to 128.33 tok/s. The other
eleven prompts went from 55.74 to 57.27 pooled HTTP tok/s, with ten
changed answers. Keep this approximation opt-in.

## Count changed answers and extra tiles when cutting expert work

On Thor with `3e9a563`, lowering the expert mass from 82% to 50%,
65% or 75% changed the greedy Fibonacci completion. Each needed at
least four extra target tiles. At 82%, `--vocab 8192` preserved that
one answer and sped up decode, but it changed ten of the other eleven
answers and reduced their pooled HTTP throughput. Keep the vocabulary
cap opt-in. Text equality measures consistency with the shipped Exuo
profile. It says nothing about which answer is better.

| Mass | Target cap | Fibonacci tiles | Decode, tok/s | Same text | Other matches | Other HTTP, tok/s |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 82% | Full | 7 | 109.07 | Yes | 11/11 | 57.05 |
| 50% | Full | 11 | 88.35 | No | 1/11 | 56.55 |
| 65% | Full | 11 | 78.55 | No | 3/11 | 55.19 |
| 75% | Full | 12 | 72.49 | No | 4/11 | 54.28 |
| 82% | 8,192 | 7 | 128.99 | Yes | 1/11 | 52.23 |
| 65% | 8,192 | 14 | 74.66 | No | 1/11 | 51.68 |
| 50% | 8,192 | 13 | 88.42 | No | 0/11 | 57.30 |

For the [request timings](../thor-expert-vocab.csv), start a fresh
`./cfllm -j 1 -p PORT --expert-mass P etc/qwen4-exuo.toml` for each
row. Add `--vocab 8192` for the capped rows. This selected 8,086 rows
for both target and draft. Full runs scored 142,742 target and 32,662
draft rows. Use zero-based indices into `PROMPTS` in
`tests/data/bench-qwen4.jsonl` and send one greedy request at a time
for up to 48 tokens. Send index 3 nine times, discard the first three
and take the median decode rate. Send each other prompt once in the
recorded order. Divide their total output tokens by total HTTP time.
The sweep ran once in table order with uncontrolled clocks.

## Share the activation across four grouped down channels

For aligned, multi-token NVFP4 routes, `68e25db` gives a warp four
neighboring down channels. All four read the same activation. Each
weight still serves up to four slots of the same expert. Keep two
channels on the ungrouped path and keep the gate/up layout separate.
Doubling gate/up width slowed a synthetic trial from 358 to 439 µs.

Check the generated register count with `ptxas -arch=sm_110 -v`.
The original two-channel grouped kernel used 64 registers. Four
channels with a statically expanded singleton path used 80. Retaining
the uniform stripe loop for the singleton brought that down to 72
without spilling. On 32 synthetic groups with 18 singletons, seven
pairs, three triples and four quadruples, median down time went from
189.54 to 165.86 µs. Splitting out groups by occupancy cost another
launch and took 171.52 to 192.87 µs. On five warm Fibonacci decodes
per variant under Nsight Systems, grouped down time went from 44.81
to 39.27 ms. Gate/up still took about 80 ms.

## Keep a DFlash2 proposal on one CUDA stream

In `3e9a563`, cache the rotary angles once per position and enqueue
normalization and rotation alongside the projections. Reuse query
storage for gate/up only after attention reads it. Keep each launch's
descriptors alive until the stream drains, including on failure. For
a KV write across the ring boundary, filter the whole input before
splitting the write. Preserve the ARM64 eight-way sum of squares and
horizontal reduction order. Run `make check-dflash-window` to compare
the written keys and values, residuals, filter coefficients, logits
and proposal IDs against the host path.

In two single-worker traces, each seven-block decode added 105 grids
and removed 98 stream waits. Each five-layer block now needs one wait
instead of 15. Across five complete warm decodes per trace, median
GPU gaps fell from 42.66 to 39.33 ms. The two new kernels took about
1 ms combined. Count the gaps as well as the waits.

## Measure both isolated changes and the shipped server

The [isolated runs](../thor-grouped-stream-isolated.csv) switched
paths inside a temporary four-worker server, one client at a time.
Repeat ABBA BAAB, discard the first eight requests, then take the
median over 36 requests per path. Each requested 48 greedy tokens for
`def fibonacci(n):` and accepted 40 of 45 proposals. Text matched.
The second experiment kept four down channels enabled throughout.

| Change | Before decode, tok/s | After decode, tok/s | Before phase, ms | After phase, ms | Faster HTTP pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two to four channels, verification | 119.51 | 121.76 | 351.75 | 346.15 | 29/36 |
| CUDA normalization and rotation, draft | 115.30 | 115.82 | 41.20 | 39.40 | 22/36 |

For the [production runs](../thor-grouped-stream.csv), launch both
revisions with `./cfllm -p PORT etc/qwen4-exuo.toml`, run
`tools/bench-qwen4.sh --pairs=16 PORT1 PORT2`, restart in reverse
order and repeat. Exclude rounds zero through three per launch.
The target scored all 142,742 rows. All 24 warm pairs matched.

| Revision | Median decode, tok/s | Median HTTP, tok/s | Pooled HTTP, tok/s |
| --- | ---: | ---: | ---: |
| `d8f1b41` | 112.84 | 103.58 | 102.61 |
| `3e9a563` | 112.31 | 102.80 | 103.00 |

The combined build won nine HTTP pairs. There was no clear single-client
gain across processes. With `./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat 1 -p PORT1 -p PORT2 qwen4`, both builds produced the same 1,152 measured
tokens across the two launches. Baseline rounds took 7.584 and 7.813 s.
The new rounds took 7.616 and 7.364 s. Pooled throughput rose from
74.82 to 76.90 tok/s. Clocks were uncontrolled and the gain came from
the second launch. Repeat both orders before extrapolating.

## Reuse query and key norms across value rows

CFLLM `cb78bc9` assigns four adjacent DeltaNet value rows to a warp.
A 128-row head divides evenly into these groups. Each warp now reads
and normalizes one query and one key for four rows. Each row keeps the
original FP32 reduction tree, update order and replay offsets. The
recurrence grid shrinks from 1,024 to 256 blocks of 128 threads. The
replay grid still has one warp per row.

On Thor, compile the CFabric PTX with `ptxas -arch=sm_110 -v`. The
one-row and four-row kernels used 40 and 48 registers respectively,
with zero spills. An eight-row experiment reached 90 registers.

A synthetic test called `cuda_delta` with precomputed QKV, no output
projection and a device replay buffer. Each timing includes recurrence,
gating and a stream wait. Alternate the order of the four variants and
two block sizes. Discard two groups and take the median of 18 groups of
60 calls. These are microseconds per call for 128-thread blocks.

| Tokens | 1 row/warp | 2 rows/warp | 4 rows/warp | 8 rows/warp |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 22.66 | 20.63 | 20.72 | 22.51 |
| 2 | 28.37 | 24.75 | 24.90 | 28.71 |
| 4 | 41.41 | 34.94 | 35.45 | 41.14 |
| 8 | 68.72 | 56.95 | 54.87 | 67.83 |

A second test with host-visible replay storage compared the outputs,
state and recorded steps byte for byte for all widths from one through
eight. Run `make check-qwen4-cuda check-qwen4-verify check-qwen4-tiles`
for the convolution layouts and checkpoint comparisons with serial
execution. Across 24 warm HTTP pairs on Fibonacci the recurrence change
alone won 16, moving the median from 95.62 to 96.62 tok/s.

## Count the verification passes saved by a draft shortlist

CFLLM `e488431` uses the 20 strongest slice winners from each target
row to refresh the next draft's vocabulary pages. The CUDA peak
reduction already supplies a winner per 512 tokens. Ranking those
winners on the host needs no extra launch or full logit scan. Recent
page scores halve after each tile. Discard them between requests,
including prefix hits. Keep target selection independent of the draft.

A single-worker trial cycled four draft caps in forward and reverse
order through the twelve prompts in `tests/data/bench-qwen4.jsonl`.
Each column covers 24 requests for 48 greedy tokens after warmup. The
target scored all 142,742 rows. All four caps gave the same text.
The 65,536 control kept prompt selection in both runs.

| Draft cap | Prompt only, accepted | With hints, accepted | Prompt only, tiles | With hints, tiles |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 778 | 778 | 352 | 352 |
| 32,768 | 776 | 784 | 358 | 346 |
| 16,384 | 762 | 780 | 368 | 348 |
| 8,192 | 738 | 760 | 374 | 356 |

The shipped Exuo profile requests 32,768 draft rows. The last partial
control page brings the actual count to 32,662. A separate one-worker
trial of `--vocab 8192` also limited the target. Median Fibonacci
decode climbed from 105.74 to 122.83 tok/s across eight warm samples
per setting. Quicksort fell from 113.66 to 72.29 and GCD from 92.93
to 73.06. Both answers changed. Keep target truncation opt-in.

For the [paired HTTP measurements](../thor-draft-pages.csv), compare
the inference code from `ff736cb` with both changes above. Use
`./cfllm -p PORT etc/qwen4-exuo.toml` with four workers, the same
82 percent expert mass and BF16 projections. Use each version's draft
budget. Run `tools/bench-qwen4.sh --pairs=16 PORT1 PORT2`, restart
in reverse order and repeat. Exclude rounds zero through three per
launch. A single client requested 48 tokens for `def fibonacci(n):`.
All 24 warm pairs matched and accepted 40 of 45 proposals. The new
build won 17. Decode excludes prefill and counts the last 47 tokens.

| Inference revision | Draft, ms | Verification, ms | Decode, tok/s | HTTP, tok/s |
| --- | ---: | ---: | ---: | ---: |
| `ff736cb` | 58.05 | 398.40 | 102.71 | 94.95 |
| `e488431` | 47.80 | 398.30 | 105.69 | 97.64 |

With `./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat 2 -p PORT1 -p PORT2 qwen4`
all 2,304 measured tokens per version matched. In the first startup
order, aggregate throughput went from 65.78 to 69.66 tok/s. In the
reverse order it went from 68.81 to 73.74. Pooled throughput rose
from 67.26 to 71.64 tok/s. Clocks and competing work were uncontrolled.

For a [second set of twelve prompts](../thor-draft-holdout.csv), send
the prompt strings as literal UTF-8 to a single loopback client on the
same four-worker servers. Decode the CSV's literal `\n` as a newline.
Use greedy completions of up to 48 tokens. The candidate also includes
`e4c6b88` for JSON escapes. Alternate request order per prompt, discard
round zero per launch and reverse server startup order on restart.
All 48 measured pairs agreed, including a 36-token SQL answer. Pooled
HTTP throughput across 2,256 tokens per build rose from 52.93 to
54.88 tok/s. The first launch was tied at 53.03 and 53.04 tok/s.
The second launch gave 52.84 and 56.87 tok/s respectively.

## Budget device time separately from the gaps

On Thor, profile one worker with Nsight Systems and inspect five complete
warm Fibonacci requests with `tools/thor-waits.py TRACE.sqlite --waits
--decode --skip START --take 6428`. Locate each start at the first mixer
after a deliberate 140 ms client pause. Exclude partial requests.
The decode section starts after prefill's peak reduction. Medians were
394.68 ms of device span, 353.04 ms of kernel time, 43.22 ms between
kernels and 0.75 ms of host wait time after kernels finished. These
are separate medians. Time waiting on running kernels overlaps device
work and cannot be subtracted again.

At 150 decode tok/s, 47 tokens have a budget of 313.33 ms. Even
eliminating every gap would leave about 40 ms of excess kernel time
in this trace. Grouped expert gate/up and down took 72.03 and 44.63 ms,
joined QKVZ 42.34 ms and recurrence 8.78 ms. Test expert bandwidth and
projection traffic before pursuing more host wait reductions.

## Queue the draft filter with its consumers

CFLLM `deebbb6` queues the DFlash2 coefficient projection, two-tap
filter and consuming projections together. The output filter adds
directly to the residual. Each thread reads both taps from an
unchanged input. When draft attention crosses the KV ring boundary,
the host filters the whole tile before the two projections. Splitting
the filter there would drop the previous token from the second span.

On Thor the ARM64 object and CFabric PTX use a rounded product, a
fused multiply-add for the preceding row and a separate residual add.
`ptxas -arch=sm_110 -v` reported 22 registers and zero spills. The
checkpoint test compares every proposal length, logit, ID and width
with host convolution, including a wrap three rows into a block.

For five complete warm HTTP requests per build on one worker, profile
the CUDA driver and export SQLite. Use `tools/thor-waits.py TRACE.sqlite
--waits --skip START --take COUNT` on each request. Associate host
calls with the last submitted grid. The median time still inside
`cuStreamSynchronize` after that grid ended was under 1 ms in total.

| 48 output tokens | Kernels | Waits | Host waiting, ms | Return tail, ms | Device span, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Host filters | 6,288 | 976 | 422.60 | 0.963 | 478.62 |
| CUDA filters | 6,428 | 906 | 411.09 | 0.899 | 459.75 |

These spans exclude startup packing. The 140 new grids ran for a
median 0.426 ms combined. Seven blocks each avoided ten waits.
The host still normalizes the draft and applies rotary embeddings.

For the [unprofiled measurements](../thor-dflash-filters.csv), start
both builds with `./cfllm -p PORT etc/qwen4-exuo.toml`, using the
default four workers. Run `tools/bench-qwen4.sh --pairs=16 PORT1 PORT2`
and reverse startup order on a second launch. Exclude rounds zero
through three per run. All 24 measured pairs of `def fibonacci(n):`
matched text and accepted 40 of 45 proposals. The new build won
14 pairs. The table shows medians for one HTTP client.

| Commit | Draft, ms | Verification, ms | Decode, tok/s | HTTP, tok/s |
| --- | ---: | ---: | ---: | ---: |
| `6562639` | 61.25 | 389.90 | 103.55 | 94.65 |
| `17486c4` | 54.05 | 389.20 | 106.31 | 97.26 |

With `./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat 2 -p PORT1 -p PORT2 qwen4`,
four measured rounds in the same two startup orders produced 2,304
matching tokens per build. Aggregate throughput went from 71.14 to
71.83 tok/s. The first order favored the baseline by 0.12 s over two
rounds, the other favored the new build by 0.43 s. Repeat before
relying on a concurrency gain.

We also tested a CUDA Graph for the four packed mixer kernels. Two
servers with reversed startup order gave replay 9 wins in 24 warm
pairs, at 94.17 versus 94.98 median HTTP tok/s. Switching modes within
one worker gave replay 12 wins in 24 pairs. Keep direct launches.
Across the 96 measured requests in the latter run, prefill peaked at
43.16 ms, with no major faults or process disk reads. The earlier
1.661 s outlier remains unexplained.

## Copy the live draft window

CFLLM `17486c4` initializes position tags and copies at most two ring
spans per key or value array. For 128 template tokens this copies
1.25 MiB across five layers. The original copy covered 20.08 MiB.
Unused slots are outside the causal window. Each caller fills target
taps before appending them. Run `make check-dflash-window` with
`MALLOC_PERTURB_=173` on glibc to exercise reuse with nonzero memory.

In an alternating allocation, clone and free test on Thor, median
time over ten warm samples fell from 1,513 to 66 µs for 128 tokens
and from 1,407 to 1,180 µs at position 2,112. In a separate HTTP test,
all 14 responses matched, including 13 cache hits of 136 template
tokens each. Median prefill on those hits was 150 versus 154 ms.
The isolated savings did not give a measurable chat speedup.

## Measure packed projections at serving concurrency

CFLLM `516cb71` uses one 192-block Tensor Core grid for Qwen4 DeltaNet
QKV and Z on a single decoder. The two BF16 weights have 2,048 input
columns, occupy consecutive whole tiles in one allocation and share
the same activation. Convolution, recurrence and gating read the
12,288-wide result directly. Servers with multiple workers keep the
128-block and 64-block grids. This choice is fixed before serving.
Tests compare both layouts with independent projections for one to
eight rows, including nonzero gates, history and recurrent state.

On Thor, trace `./cfllm -n 48 run etc/qwen4-exuo.toml 'def fibonacci(n):'`
with `nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite`.
Use `tools/thor-waits.py TRACE.sqlite --top 200` to separate mixer,
QKV, Z and QKVZ. Two warm traces per layout ran in separate, joined,
joined, separate order. All produced the same text and accepted 40 of
45 proposals in seven DFlash2 blocks. One prefill and seven verifier
passes saved 30 launches each. Whole-trace kernels fell from 6,668 to
6,428. Both layouts made 977 calls to `cuStreamSynchronize`.

| Warm trace | QKV plus Z, ms | All kernels except packing, ms | Span excluding packing, ms |
| --- | ---: | ---: | ---: |
| Separate A | 64.72 | 551.78 | 915.93 |
| Joined A | 52.04 | 523.43 | 851.82 |
| Joined B | 55.84 | 519.94 | 845.42 |
| Separate B | 65.06 | 524.42 | 874.05 |
| Final single decoder | 61.11 | 496.27 | 839.85 |

The final binary repeated the launch counts and text on both a warm
run and the first run after full MTP. The latter took 5,952 ms from
the first non-packing kernel to the last. Separate checkpoint switches
from warm kernel timings.

Offline `ptxas -arch=sm_110 -v` and `cuobjdump -sass` showed the same
two HMMA sites and 40 registers in `tiled`. Row strides left
`deltaconv` at 31 registers and `delta` at 40. The gate went from 24
to 26. None spilled. The runtime still loads PTX through the driver.

To isolate the layouts, a temporary server alternated them between
requests with the same weights, streams and stride-aware consumers.
With one worker and the 48-token completion above, joined won 14 of 20
warm pairs. Median HTTP throughput rose from 90.56 to 91.51 tok/s.
With four workers, run `./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat 9 -p PORT qwen4`.
Keep one layout throughout each twelve-prompt round, then switch in
ABBA order. Discard the first round per layout and invert the order on
restart. All 240 completions matched in text and token count.

| Four clients, warm aggregate tok/s | Separate | Joined |
| --- | ---: | ---: |
| Separate first | 71.02 | 67.52 |
| Joined first | 70.83 | 69.32 |
| Both orders, 4,608 tokens per layout | 70.92 | 68.41 |

Independent servers forced to each layout also favored separate grids
with four clients, 70.01 versus 68.54 tok/s over 2,304 tokens per layout.
With one client on those four-worker servers, joined won only 11 of
24 warm pairs. Keep single-stream kernel savings and concurrent HTTP
throughput as separate acceptance checks.

For the [single-worker samples](../thor-qkvz.csv), launch both binaries
with `-j 1 -p PORT etc/qwen4-exuo.toml` and use
`tools/bench-qwen4.sh --pairs=16 PORT1 PORT2`. Reverse startup order
for run two. Repeat with 28 pairs per launch for runs three and four.
Keep all samples in the file and exclude rounds zero through three per
launch from the table. The client times the full HTTP request. Decode
comes from the server log. Aggregate throughput divides total output
tokens by summed HTTP time.

| Runs | Layout | Pairs | Median decode, tok/s | Median HTTP, tok/s | Aggregate HTTP, tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 1–2 | Separate | 24 | 97.54 | 88.44 | 87.65 |
| 1–2 | Joined | 24 | 99.13 | 89.53 | 81.69 |
| 3–4 | Separate | 48 | 101.11 | 91.86 | 91.45 |
| 3–4 | Joined | 48 | 102.21 | 92.44 | 91.87 |
| All | Separate | 72 | 99.73 | 90.32 | 90.15 |
| All | Joined | 72 | 100.79 | 91.55 | 88.20 |

Joined won 44 of 72 warm pairs with identical output. Run one, round
eight took 1.661 s on the joined server. Its four-token prefill ran at
3.36 tok/s and decode at 100.45 tok/s. That stall reduced aggregate
throughput across all runs. The cause remains open. Record prefill and
decode separately before attributing a slow request to a kernel.

## Count idle helpers and kernel CPU time at a checkpoint switch

CFLLM `880cc20` starts a decoder's CPU helpers on first parallel work.
Warm CUDA routes need no pool after the expert views have been bound.
`a9b8408` prepares even and odd layers concurrently, joining the second
reader before listening. With one configured CPU thread or if creating
the helper fails, the caller prepares every layer. This limit applies
only to CUDA warmup. CPU inference and on-demand routes still use the
configured lane count.

On Thor the warmed four-worker Exuo process went from 35 threads to
14 with deferred pools and seven with the temporary reader. Thread
counts include CUDA driver threads. With `--no-warmup` the process
started with seven threads and reached 35 during the first twelve
requests. Keep the four HTTP workers independent of helper counts.

We switched from Exuo to `--mtp etc/qwen4.toml`, waited for the server
to listen, stopped it and launched `etc/qwen4-exuo.toml`. One process
ran at a time. We tested the two-reader build first, then repeated the
sequence on `20f1cf3`. These are single samples on the original files
with a shared Linux page cache. Ready time starts at process launch.
Kernel CPU seconds sum system time over all threads from launch until
readiness, measured with `/proc/PID/stat`. Read volume comes from
`/proc/PID/io`.

| Model | Readers | Ready, s | Kernel CPU, s | Read, MiB | First 12 requests, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full MTP | 8 | 21.39 | 85.01 | 12,228 | — |
| Full MTP | 2 | 17.83 | 27.63 | 15,785 | — |
| Exuo | 8 | 19.58 | 93.36 | 13,508 | 11.01 |
| Exuo | 2 | 21.07 | 32.84 | 14,274 | 11.43 |

Two readers cut combined kernel CPU time by 66%. Wall time varied.
The Exuo launch through the first batch took 32.50 versus 30.59 s,
with identical outputs. During Exuo warmup the system-wide direct
reclaim counter rose by 1.81 million pages with two readers and 3.02
million with eight. Track reclaim, disk activity and per-process CPU
time separately. One reader took 28.11 s to start full MTP. Sorting
all validated views by address and touching them in order took 25.78 s
with two readers and 26.23 s with four, so we kept batched prefetch.

## Prepare sparse descriptors once and measure page advice separately

CFLLM `dc8a4d1` resolves all 128 PLE shard descriptors before sharing
them with request workers. Two decoders could previously assign the
same descriptor concurrently. Resolving the tensor metadata leaves
the 128-byte row reads on demand.

On Thor the twelve Exuo prompts touched about 51 MiB in five sparse
shards. To isolate those reads, we recorded the process's mapped pages
after the reference run and copied the headers and resident pages into
temporary sparse files. We discarded cached pages for those private
files before each launch. This setup measures only this prompt set.
All text and counts matched the original files in both rounds.

A probe requested `MADV_WILLNEED` for the sixteen rows per token before
layer zero. In two four-client runs with server order reversed, the
first round added zero major faults with advice and 12,789 per run
without it. The advised rounds took 8.701 and 8.799 s against 8.668
and 8.686 s on demand. The cached repeats took 8.500 and 8.137 s
against 8.410 and 8.396 s. We dropped the extra calls. Fault counts
alone cannot explain the long [checkpoint switch](../qwen4-thor.md#cold-starts-with-routed-experts).

## Measure expert reads before and after listening

One short prompt reaches only a fraction of the routed experts. CFLLM
`a39f657` uses the CPU pool during CUDA warmup to bind and read the
target experts in batches of up to 64 per lane. Each lane owns complete
layers and uses the validated router width. The Exuo weights and scales
span about 16 GiB. Keep the sparse embeddings and the separate MTP
expert banks lazy. The read-only pages remain reclaimable.

Run `./tests/qwen4-pages.sh` on Thor. With four Exuo workers the mapped
dense weights occupied 21,782,584 KiB after warmup and 3,784,720 KiB
with `--no-warmup`. Only 224 KiB and 0 KiB of the 20,713,632 KiB of
sparse mappings were resident respectively. Use one worker to isolate
the MTP vocabulary head. Multiple workers also prepare shared projections
before listening. The single-worker lazy MTP check saw 1,042,048 KiB of
file-backed memory.

Separate disk reads from steady-state decoder work. Use private copies
of the affected shards for cold trials, reverse launch order and report
the time from process start through the first batch. Keep the cached
restart and second batch in the [same table](../qwen4-thor.md#cold-starts-with-routed-experts).

## Check serial fallback on prompts that recover

CFLLM `96063f7` keeps packed DFlash2 active when eight tiles commit at
least twelve tokens. Count corrections and bonuses. Recheck every
eight tiles. MTP and unpacked targets keep their four-tile rules.

The Exuo completion for `Large language models can` used to stop
drafting after twelve commits in eight tiles. It then needed 35 serial
steps to reach 48 output tokens. Continuing the draft reached the same
text in 24 blocks. On one client, the warm request fell from 1.56 to
1.25 seconds with fallback disabled in a probe. Keep the cutoff for
windows with eleven or fewer commits. On a separate set of twelve prose
prompts the lower cutoff gave 48.10 versus 46.35 aggregate tokens/s in
one warm four-client round. Some prompts took longer.

Record request latencies and whole-round throughput. A worker can wait
for one stream while other streams execute. An Nsight Systems trace
of three mixed rounds on Thor recorded 57.95 cumulative seconds in
`cuStreamSynchronize` across four workers in about 27 seconds of wall
time. Those waits overlap. Check stream and kernel intervals before
assigning a stall to CPU synchronization.

## Reuse a CUDA decoder allocation on short requests

The 30 recurrent layers alone hold 62.8 MiB of FP32 state. CFLLM
`2fa319a` retains one fixed-size allocation per CUDA decoder, frees KV
and MTP storage, and clears the entire allocation on reuse. A live
prefix snapshot remains separate. Account for about 63 MiB per idle
worker after first use, roughly 253 MiB across four workers.

On Thor, one client sent the same four-token Exuo Fibonacci prompt to
two four-worker servers. Discard four warmup pairs per output length,
alternate order for 20 measured pairs, then repeat with ports exchanged.
At one output token the median request fell from 44.16 to 42.42 ms
and reuse won 30/40 pairs. At eight output tokens it fell from 159.23
to 155.21 ms with 26/40 wins. Text and token counts matched. The
four-client 48-token mix showed no consistent gain from reuse alone.

## Measure both sides of a moved stream wait

CFLLM `d2d5a21` schedules the two 32-row DeltaNet projections first.
The host computes the original FP64 decay and rate expressions while
the same CUDA stream produces QKV and Z. Only use this schedule with
packed matrices and persistent arguments. The first tile still waits
for all projections. The convolution consumes QKV on the same stream.

On Thor, each 48-token Exuo Fibonacci decode had 210 such sequences.
The gap immediately before convolution fell from 6.51 to 0.44 ms
summed across the sequences, taking medians over three warm decodes.
Include the earlier wait for the small projections as well. Total gaps
between the end of mixing and the start of convolution changed from
7.91 to 5.17 ms and the entire interval from 63.26 to 61.04 ms.
Reusing mixer device scratch for both outputs took 64.93 ms in another
trial. Keep their existing per-worker buffers.

Single-client HTTP rates with and without overlap were close. The
overlapped version won 9/20 warm pairs at 96.59 versus 95.02 median
tokens/s. Report the [concurrent rounds](../qwen4-thor.md#scratch-allocation-packed-lanes-and-deltanet-scheduling)
separately, including slow fallback requests.

## Select packed half lanes without changing the dot product

CFabric `452089bf3` recognizes a logical shift of 16, 32 or 48 bits
feeding `cf_cuda_from_f16`. Splitting the original word into four half
registers lets the driver select the upper half directly. Inspect
`nvdisasm -c` after assembling with `ptxas -arch=sm_110 -v`. Both
grouped expert kernels gained 32 static `HADD2.F32` instructions using
`H1_H1` and lost 64 instruction slots overall. Gate/up still used 72
registers and down used 64. Neither spilled.

The device test compares the packed bits and all four converted floats
for every 16-bit E2M1 word, including negative zero. Keep the sequence
of FP32 products fixed. Hoisting conversions into named floats changed
which product was fused into the sum. Fibonacci still returned the same
text, but proposed 48 tokens instead of 45.

With the same 2 KiB mixer scratch and 128-thread blocks, total grouped
expert time across one 48-token Exuo Fibonacci decode went from 129.25,
128.94 and 129.00 ms to 125.32, 125.65 and 125.76 ms in warm traces.
Changing projection and routed expert grids to 512-thread blocks took
121.88 ms for gate/up alone. Replacing two 64-bit loads with one 128-bit
load also regressed gate/up from 81.97 to 86.42 ms. Count actual
instructions, spills and elapsed time before changing load width.

## Size block scratch from the kernel

CFabric `29a37f648` lets kernels request a constant number of shared
bytes. With CFLLM `c77bb09`, `ptxas -arch=sm_110 -v` reported 2,048
bytes for `hcdown`, 8,224 for `hcres`, 2,080 for draft attention and
1,840 for Stories. All four had zero spills. Older compilers keep the
16 KiB allocation and emitted identical PTX to the previous build.

On Thor the 128-thread mixer down block writes four sums per thread.
Reserving 4 KiB alone reduced median kernel time from 30.62 to 21.27 ms
across three warm 48-token Exuo Fibonacci decodes in Nsight Systems.
Reserving exactly 2 KiB gave 21.22 ms in a repeat. Removing token guards
alone gave 30.51 ms. Doubling the work to eight inputs per block took
25.28–25.90 ms with 4 KiB. Preserve the four-input reduction tree.

Against `34cfb79`, the single-client HTTP result was inconclusive.
After four discarded pairs per launch and reversing server order halfway,
the new build won 10/20 pairs at 92.39 versus 93.87 median tokens/s.
With four workers and four concurrent clients, each warm round of
The `cfllm bench` workload returned 576 matching tokens. Aggregate
throughput rose from 61.25 and 60.98 to 66.06 and 65.58 tokens/s.
The first pass gave 57.06 and 62.15 respectively.

In the original four-stream trace, only 2.23% of an 8.71 s interval
with all streams active had no running kernel. To measure this, take
the union of kernel intervals within the common time range. Summing
individual stream gaps double counts overlapping work.

## Publish a validated expert once per checkpoint

The expert views on Thor borrow immutable weights, scales and factors
from the mapped snapshot. Sharing them removes 640 KiB of storage per
additional CUDA decoder and avoids repeating the same page preparation
as successive requests reach different workers. Keep input activations
and output slots private. Clear the views when replacing the snapshot.

On a cold lookup validate all three projections before claiming the
slot. A worker that loses the claim already has its own complete batch
and can launch immediately. Read a shared slot only after an acquire
load sees the release that published it. The CFabric ARM64 binary uses
`ldar` for the hit path, `ldxr` and `stxr` to claim a slot and `stlr`
after filling it.

Against `5995c59`, median HTTP output for the 48-token Exuo Fibonacci
request rose from 75.44 to 86.75 tokens/s with four workers, nine wins
and matching text in ten pairs. Each launch discarded one initial pair
and measured five alternating pairs. Server order reversed halfway.
This tests the cost of reaching new workers before every worker is warm.

## Pair adjacent down channels to reuse FP32 inputs

The NVFP4 gate and up projections already shared each four-value input.
For down, let the same warp compute two neighboring 512-column dot
products with separate weights and scales. This halves the down grid
and activation load instructions per output. The weight traffic and
order of each dot product stay the same. Check the first and last pairs
with different signs and scales.

On sm_110 the grouped kernel went from 48 to 64 registers with no spills.
The single-token kernel stayed at 40. In three warm Nsight Systems
decodes of 48 greedy Exuo Fibonacci tokens, median grouped down time
fell from 67.38 to 46.98 ms. The full span fell from 466.38 to 458.08 ms.
Gaps between kernels increased from 48.30 to 57.96 ms.

At four workers, one discarded request left three workers cold. Median
HTTP throughput in the first ten pairs was 74.41 → 73.80 tokens/s.
With four discarded pairs per launch and server order reversed halfway,
the new build won 16/20 warm pairs at 90.83 versus 87.54 tokens/s.
All outputs matched. Report the two regimes separately.

## Share the CUDA context across concurrent requests

On Thor four HTTP clients sent twelve distinct greedy Exuo prompts,
each with 48 output tokens. After a first pass, the same workload
delivered 49.56 aggregate tokens/s with one request worker and 59.79
with four. Each completion matched the reference. These are aggregate
rates from one warm pass, including prefill and queueing. Measure
single-client latency separately.

Four processes with independent CUDA contexts delivered 33.38 tokens/s
on the warm pass and packed the same 1,760 MiB of weights four times.
Share one primary context. Give each submitting thread its own stream,
launch storage, replay and score buffers and CPU queue.
Keep rotary positions and the target and draft prefix caches local to
the owning decoder. Compare concurrent requests of different lengths
and contents against one serial target. Test a stalled HTTP reader too.
The [reproduction commands](../qwen4-thor.md#concurrent-request-workers)
include a later comparison with shared expert views and paired down
channels.

## Share accepted DeltaNet coefficients across a warp

The verification kernel already recorded one update per value row and
one decay per head. Replay those coefficients across four columns per
lane in the same order as the original update. Only the last three raw
inputs survive in the convolution history. Retain the older entries on
one- and two-token commits. Check every commit length against serial
logits, taps, live KV, PLE and recurrent state with both input modes.

On Thor the 48-token Exuo Fibonacci request spent 13.46 ms in replay
with one column per lane. Updating only the final history took 13.26 ms.
Two columns per lane took 7.79 ms and four took 5.57 ms. Unrolling all
seven steps at four columns took 5.43 ms. Keep the loop. Each number is
a median of three warm Nsight Systems decodes. The shipping loop uses
36 registers and no spills on sm_110. Across ten warm HTTP pairs with
server order reversed halfway, median output rose from 82.14 to 82.92
tokens/s with six wins and matching text throughout.

## Reprice the fallback window after speeding up verification

On Thor, one warm four-row Exuo verification took about 43–45 ms.
Drafting added 9–11 ms and a serial step cost 32–34 ms. Packed DFlash2
can therefore pay for itself around 1.6 committed tokens per pass.
The original policy stopped at 13 or fewer tokens after eight passes.
See the [later measurements](#check-serial-fallback-on-prompts-that-recover)
for the current cutoff.

The C prompt `int main(int argc, char **argv) {` committed 1, 2, 1, 2
tokens in its first four passes, then 4, 4, 8, 4. A permanent cutoff at
ten tokens after four passes forced 41 serial steps. Test a difficult
opening followed by a predictable continuation alongside low acceptance
prose and easy code. The [HTTP parity test](../../tests/dflash-http.sh)
compares this continuation with the serial target.

Across 12 greedy prompts at 48 tokens, the change reduced total warm
loopback HTTP time from 62.29 to 51.74 seconds. All 48 pairs matched
text. Each launch measured two pairs per prompt in alternating order
after a warmup. The second launch reversed server order. Median output
rates in tokens/s were 28.34 → 58.94 for C, 30.05 → 45.33 for the
largest planet, 29.51 → 52.48 for the rainbow and 29.42 → 29.36 for
the sea poem. Only 25 of the 48 pairs improved.

Check timing drift on prompts with identical work. Fibonacci, GCD and
quicksort were 3–5% slower in that comparison despite identical passes
and draft decisions. Alternating both policies inside a single process
for four warm pairs per prompt gave 83.32 → 82.58, 73.55 → 75.50 and
86.62 → 89.31 tokens/s respectively. C still rose from 27.99 to 58.67.

## Measure the distance between two reads of a projection

On Thor, one warp handling eight tokens uses 96 registers in `prefill8`.
The aligned `split8` kernel at `28465ba` handles four tokens per warp
and uses 63 registers with CFabric `22197a3c0` and 64 with NVCC. Neither
spilled. One grid writes all eight outputs per channel. Each weight is
read twice, so test how far apart the two reads can be. The preferred
order changed between a single resident matrix and a rotating set.

For 2,048 outputs and 4,096 inputs a resident synthetic projection
took about 119 µs with one warp per output and 92 µs with two successive
passes over all 2,048 outputs. That second schedule barely helped in a
real request. Median GPU times below cover three warm Exuo Fibonacci
decodes. Each decode used 150 eight-token DeltaNet projections and 30
eight-token DFlash MLP down projections. The latter have 6,144 inputs.

| Output rows between reads | DeltaNet output, µs | Draft down, µs |
| --- | ---: | ---: |
| One read, eight tokens | 173.7 | 316.6 |
| 2,048 | 171.5 | 236.6 |
| 256 | 126.5 | 184.5 |
| 128 | 129.6 | 190.1 |
| 32 | 141.8 | 208.3 |
| 1 | 142.3 | 212.1 |

Keep the four-byte position counter after the DFlash arrays. At the
front it shifts the activation pointers by four bytes, disabling paired
loads and the split grid for its context projection. Check aligned and
shifted inputs against serial projections, then verify every rejection
length. Compared with the expert-only change, the new grid and layout
together won 20/20 warm HTTP pairs at 85.15 versus 80.62 tokens/s with
matching text. The two experiments have independent controls.

## Match NVFP4 loop unrolling to the number of active tokens

On Thor the 48-token greedy Exuo Fibonacci request used 13,564 routed
expert slots across seven target passes. After prefill, the 280 layer
calls produced 4,525 singletons, 1,651 pairs, 743 triples and 877 groups
of four. The existing grouping reduced matrix reads to 7,796 sets.
The old triple path computed a fourth dot product for a duplicate input
and suppressed its store. Count that extra work separately from reads.

CFLLM `200f776` unrolls four 128-column stripes for one token, two for
a pair and one for three or four tokens. Triples issue only three dots.
The column order, FP32 reductions, output slots and grid counts stay
fixed. With CFabric `22197a3c0` and three warm Nsight Systems decode
windows per build, median grouped gate/up time fell from 90.35 to
82.46 ms and down from 70.24 to 67.21 ms. Limiting groups to pairs
instead took 180.59 ms combined. The smaller register count did not
recover the cost of reading more matrices.

In four alternating sets of five warm HTTP pairs, median output rose
from 79.96 to 82.15 tokens/s, with 17/20 wins and matching text in all
pairs. The isolated `bench-qgpu` distinct-expert test does not exercise
these grouped paths. Include a real route mix when tuning them.

## Retune verification width when projection costs change

On Thor with CFabric `22197a3c0`, packed projections make eight-row
verification cheaper relative to four rows. Compare the estimated
survival of the first four draft predictions with 0.3 for packed
targets. Keep 0.6 for FP32 inputs. This decision changes how many
proposals the target checks together. The target still selects every ID.

The Exuo HTTP test warmed both servers for each prompt, alternated the
request order twice and repeated with the server order reversed. All
28 warm pairs matched text. Values are means of four output rates in
tokens/s, with 48 greedy tokens requested unless indicated.

| Prompt | Threshold 0.6 | Threshold 0.3 | Verification passes |
| --- | ---: | ---: | ---: |
| `def fibonacci(n):` | 74.90 | 82.10 | 9 → 7 |
| Same prompt, 64 tokens | 71.05 | 79.17 | 13 → 10 |
| `def gcd(a, b):` | 69.94 | 73.16 | 10 → 8 |
| `def quicksort(arr):` | 79.06 | 84.33 | 7 → 6 |
| `int main(int argc, char **argv) {` | 28.19 | 28.15 | 4 → 4 |
| Sea poem | 29.83 | 30.00 | 4 → 4 |
| Largest planet | 30.09 | 30.05 | 4 → 4 |

The last three prompts switched to serial decoding after four tiles.
Report those separately. A gain on highly predictable code says little
about workloads with low draft acceptance.

## Test packed projections at every verification width

On Thor, CFLLM `4fbfcdb` with CFabric `5021dcea1` packs 80 mixer up
matrices and 60 DeltaNet QKV and Z matrices once per checkpoint. The
1,760 MiB allocation takes one stream wait to populate. Check the source
alignment independently of the tile alignment. Some Exuo matrices start
four bytes past an eight-byte boundary. The packer reads 32-bit words.
The Chapel projection emits `HMMA.16816.F32.BF16` on sm_110 with 38
registers and no spills.

Choose projections by shape. In isolated trials, packing the 8,192 by
256 mixer cut four-input time from 25.0 to 11.4 µs. The 2,048 by 4,096
output projection went from 48.4 to 75.5 µs for four inputs, despite
improving from 118.5 to 77.4 µs for eight. Leave that one in FP32.
For each selected projection, use the same arithmetic for one through
eight rows. Switching precision by batch size could change target IDs
on rejection or at the end of a request. Run `make check-qwen4-tiles`
to check prefill, logits and recurrent state against serial execution
in the same mode, including forced rejections.

Two sets of five warm HTTP pairs used `tools/bench-qwen4.sh --pairs`
with reversed process order, DFlash2, expert mass 82%, a 65,536-row
draft budget, full target vocabulary and 48 greedy Fibonacci tokens.
Each comparison used the same binary and toggled `--tensor-cores`
against `--no-tensor-cores`. Values are median HTTP output tokens/s.

| Checkpoint | FP32 inputs | BF16 inputs on selected projections | BF16 wins |
| --- | ---: | ---: | ---: |
| Exuo | 68.31 | 75.10 | 10/10 |
| Full | 62.22 | 62.67 | 6/10 |

Both produced the same code in all pairs. Exuo needed nine verification
tiles instead of ten, so the speedup includes a change in acceptance.
The poem continuation changed on both checkpoints in a separate sample
at `9f393f3`. The France and planet prompts also changed on the full
checkpoint. Only Exuo enables this mode by default.

In five separate pairs the combined changes improved Exuo from 63.48
at `834aa07` to 73.95 tokens/s with matching text. Against the local
vLLM server the medians were 74.32 and 125.53 respectively, with different
text in every warm pair. One vLLM response returned 47 tokens. Use actual
completion counts and compare within each experiment.

## Profile packed projections with the real weight working set

CFabric `22197a3c0` loads two FP32 inputs at once on aligned packed
projections. On sm_110, the aligned inner loop has two 64-bit activation
loads and one HMMA. The shifted loop retains four 32-bit loads and the
same rounding. The kernel uses 40 registers without spills. Repeated
calls on a resident 4,096 by 2,048 matrix with eight inputs fell from
about 56 to 41 µs. Unrolling K twice instead increased time to 71 µs.

The gain shrank across 40 layers. A profiling build repeated the same
48-token Exuo request four times per process. Pack 140 weights once,
then separate the four identical sequences of 8,086 launches. The three
warm requests each had 7,312 decode kernels. Times are independent
medians in ms, after the first `cf_peaks` of each request.

| Component | Original loads | Paired loads |
| --- | ---: | ---: |
| Packed mixer up | 14.38 | 14.37 |
| Packed QKV | 39.45 | 39.07 |
| Packed Z | 25.91 | 25.86 |
| Routed gate/up and down | 166.26 | 166.24 |
| Remaining dense projections excluding heads | 134.01 | 132.70 |
| Both vocabulary heads | 41.28 | 42.63 |
| Gaps between kernels | 66.75 | 66.01 |
| Entire decode span | 565.08 | 563.52 |

With CFLLM `eca397a` and only the packed PTX swapped, 20 unprofiled
warm pairs gave 74.09 and 74.18 HTTP tokens/s. Paired loads won 7/20.
Treat the end-to-end result as flat. The complete build with paired
loads won 10/10 against `834aa07` at 74.29 versus 61.59 tokens/s and
matched the code text throughout. The two comparisons isolate different
changes. Use the [trace window options](../thor-layers.md) to exclude
the initial packing and the gaps between requests.

## Vary the output limit when optimizing DFlash2 tails

Once a CUDA draft cache is live, reserve one output for the target bonus
and try even one or two guesses. Keep the four-row entry threshold.
Use the first four corrected scores' distributions to decide whether to
verify five to eight rows together. Zero unused rows in the fixed-size
confidence buffer. Compare identical target settings before and after.

With the same Exuo prompt, limits 46–52, 63 and 64 and four warm pairs
per limit, the change in `4fbfcdb` won 29/36 FP32 and 24/36 Tensor Core
pairs. Mean HTTP output rates rose from 65.92 to 67.89 and 72.15 to
74.08 tokens/s respectively. All 72 pairs matched text. A 48-token test
alone favored the old Tensor Core schedule in three of four pairs.

## Check register use after removing memory reads

Paired FP32 loads for aligned mixer down and injection inputs kept
the reduction order in `3c45c16`. On the same Exuo workload they won
16/20 warm pairs, with median HTTP output rising from 63.55 to 64.33
tokens/s. Keep the scalar path for shifted views and test both at every
width. Replacing the NVFP4 scale table with integer decoding and a
subnormal correction increased the ungrouped gate/up register count
from 40 to 48. That variant won only 4/10 pairs at 73.12 versus 73.68
tokens/s. Keep the table. Both experiments matched text in every pair.

## Count both vocabulary heads in a CUDA trace

For the shipped Exuo profile at `d23c7db`, identify `cf_bf16` and
`cf_prefill*` launches by the effective row counts after page rounding.
Each block covers four outputs. The draft's 65,430 rows use 16,358 blocks
and the target's 142,742 rows use 35,686. Looking only for the target grid
adds about 14.6 ms of draft scoring to the other BF16 projections here.
Recalculate both grids after changing a budget or projection kernel.

On Thor, a profiling copy called `q_run` four times in the same process
with `etc/qwen4-exuo.toml`, `def fibonacci(n):` and a 48-token limit.
Nsight Systems traced CUDA calls. Each request launched the same 9,628
kernels in the same order with matching grids. Discarding the first call,
the three warm decode spans after the first `cf_peaks` per request were
703.4, 697.1 and 692.1 ms. Each span included 8,914 kernels.

| Decode component | Median ms per request |
| --- | ---: |
| BF16 projections excluding both heads | 283.7 |
| Routed gate/up and down | 192.1 |
| Other kernels including mixers and recurrent updates | 100.2 |
| Target and draft vocabulary projections | 50.2 |
| Between kernels, including host work and scheduling | 68.7 |

Medians are independent. Of the non-head BF16 projections, four-input
and eight-input kernels accounted for 111.4 and 116.5 ms respectively.
Test both widths on the grouped 12,352-output DeltaNet projection and
the 2,048-output projections. A change to the eight-input path alone
misses much of the work. Compare unprofiled HTTP throughput separately.

The same requests accepted 38 of 48 proposals in ten verification passes.
Two final serial target steps took a median 68.5 ms. This time is already
included in the table. Check neighboring output limits before attributing
short-request speedups to a kernel or a new verification policy.

## Separate GPU instruction savings from token throughput

On Thor, CFabric's `--gpu-sm=110a` turned 48 static PRMT instructions
in the NVFP4 gate/up kernel into 16 F2FP unpack instructions. Both
assemblies used 40 registers per thread with no spills. Four-token
`bench-qgpu` runs with 32 distinct experts still took about 590 µs
for gate, up and down together, including the wait. The output files
matched byte for byte. Interleave both builds and check the whole
operation before selecting a hardware-specific path.

On 2026-12-28, CFLLM `5fe259f` served Qwen4 Exuo with CUDA, DFlash2
and `--expert-mass 82`. Each row shows the median of five warm HTTP
pairs from `tools/bench-qwen4.sh --pairs` after discarding round zero.
The four-token Fibonacci prompt generated 48 greedy tokens each time.

| Requested cap | Actual target and draft rows | Full tok/s | Capped tok/s |
| --- | ---: | ---: | ---: |
| 98,304 | 98,198 | 62.15 | 63.78 |
| 65,536 | 65,430 | 61.60 | 65.11 |

All ten pairs gave identical text on this prompt. Both caps exclude
possible target answers from a vocabulary of 142,742. Measure a separate
draft-only cap against the same target policy and record acceptance.

With `--draft-vocab` and the same benchmark settings, the target scored
all 142,742 rows. All ten warm pairs matched text and accepted 38 of
48 proposals in ten verification tiles. Draft time covers all seven
blocks per request. Each row has its own full-vocabulary control.

| Requested draft cap | Draft rows | Full draft ms | Capped draft ms | Full tok/s | Capped tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 65,430 | 120.3 | 92.6 | 61.29 | 63.62 |
| 32,768 | 32,662 | 111.3 | 72.9 | 62.02 | 63.66 |

The smaller cap saved more draft time on this code prompt. Verification
still took over 530 ms per request. Acceptance on prose and other
languages can differ.

## Price the actual verification tile

With `c92f635`, `--expert-mass 82 --draft-vocab 65536` and the same Thor
setup, a trial used cost 4 instead of survival threshold 0.6 to choose
between four and eight verification rows. Five warm pairs produced the
same text. On Fibonacci, verification fell from ten tiles to eight but
median output went from 62.47 to 62.06 tok/s. On the 48-token sea poem
both accepted two proposals in four tiles before falling back. Medians
were 28.11 and 26.87 tok/s respectively. Keep the existing threshold.
Measure both the number of passes and the cost of the wider passes.

## Amortize the weight layout

CFabric `6c9a2e482` can optionally pack a BF16 head into 16 by 16 tiles.
This changes activation rounding. On Thor the resident eight-input
142,742 by 2,048 projection took 2.48 to 2.60 ms against 3.23 to 3.37 ms
for CFLLM's FP32 activation kernel. These are medians of seven groups
of three calls in each order. The GPU packer took 6.11 ms per conversion.
Allow about nine reuses to recover conversion time and account for the
extra 558 MiB if retaining both layouts. The integral test inputs give
identical results. Real activations require separate quality checks.

```sh
# From the CFabric checkout after building CFLLM
python3 bench/chapel_cuda_tiles.py --rows 2048 12288 142742 --prefill8 ../cfllm/build/prefill8.ptx
```

## Measure visible latency with reasoning enabled

On M1 Max on 2026-12-28, we ran the first four C coding turns with
`--effort medium --turns 4 --tokens 2048`. All replies finished before
the cap. Each server used the same visible history and rendered its own
chat template. These [client timings](../gpt-reasoning-m1-max.csv) use
CFLLM `5d03363` for the first run (`recent`), before changing the suffix
predictor. Each engine ran once per configuration after warmup.

| Engine | Generated tokens | Total wall s | Tokens/s including prefill | Median first visible s |
|---|---:|---:|---:|---:|
| CFLLM greedy | 866 | 28.078 | 30.84 | 3.985 |
| CFLLM adaptive | 866 | 28.321 | 30.58 | 4.187 |
| Ollama | 825 | 42.184 | 19.56 | 5.595 |

Both CFLLM runs spent 368 tokens on reasoning and returned identical
visible text. Ollama's second answer differed. The adaptive run accepted
130 guesses and rejected 68. Drafting saved no wall time here. On turn
three the greedy run reused only 176 prompt tokens after a long reply.
It took 5.92 seconds to show text despite just 2.81 seconds of reported
decode for the whole answer. Include prompt processing in latency tests.

## Compare continuations before widening a draft

For each longest suffix, keep up to five recent matches within 4,096
positions. Stop at the first 32-token match. Prefer the most frequent
next token and break ties by recency. For two to four matching tokens,
abstain without a strict majority. For three to seven matching tokens,
allow three guesses if at least two matches and a strict majority
support the same three-token continuation from the chosen source.
The existing time-based backoff and greedy verifier still decide how
many rows to execute and keep.

The [paired measurements](../gpt-draft-m1-max.csv) alternated the
previous and voting predictors on one mapping. Each turn ran twice
per policy in opposite orders, with completion replay disabled. All
generated token IDs matched within each turn, including reasoning.
Across 1,732 output tokens per policy, accepted guesses rose from
231 to 292 and rejected guesses rose from 141 to 166. Total reported
decode fell from 45.665 to 45.224 seconds, about 1%. Voting improved
mean time on three turns and regressed on the fourth. CPU compilation
overlapped the last turn. These samples do not establish a sustained
throughput gain. Compare time per useful token alongside acceptance.

The second client run (`vote`) used the same isolated build with the
Chapel predictor from `395258c`. Both CFLLM paths returned the same four
answer hashes, reasoning counts and generation lengths as before.
Adaptive CFLLM accepted 145 guesses and rejected 81. Ollama again
differed on turn two and generated 825 tokens against CFLLM's 866.

| Engine | Total wall s | Tokens/s including prefill | Median first visible s |
|---|---:|---:|---:|
| CFLLM greedy | 27.985 | 30.95 | 4.055 |
| CFLLM adaptive | 27.551 | 31.43 | 4.066 |
| Ollama | 35.559 | 23.20 | 4.705 |

Ollama wall time varied by over six seconds across runs. The difference
between CFLLM modes was under half a second in this run. The new
predictor did not reduce median latency to the first visible answer
relative to greedy decoding.

## Follow a direct conversation across the small cache limit

On M1 Max on 2026-12-28, turn 11 of the [coding benchmark](../parallelism.md#compare-coding-turns)
had 837 input tokens and a 192-token budget. Their sum crossed 1,024.
CFLLM selected an empty chat cache and recomputed the entire prompt.
With `dab1ff3` the caches exchanged roles and reused 810 tokens.
Adaptive turn 11 fell from 9.622 to 1.047 s. Greedy turn 11 fell
from 12.636 to 0.927 s. This requires an unused main slot at its
initial capacity and an exact extension of the short prompt.

The [per-turn CSV](../gpt-decode-m1-max.csv) records the original
assignment (`fixed`) and the handoff (`promote`). Each run warmed
one engine at a time in the order below. Results include prefill
and local HTTP overhead and exclude startup. The final run measured

| Engine | Tokens | Total seconds | Tokens/s | Replies matching greedy |
|---|---:|---:|---:|---:|
| CFLLM greedy | 754 | 22.241 | 33.90 | 12/12 |
| CFLLM adaptive | 754 | 20.596 | 36.61 | 12/12 |
| Ollama | 756 | 35.792 | 21.12 | 11/12 |

Adaptive accepted 234 of 293 guesses. Both CFLLM modes reproduced
all earlier reply hashes. Ollama differed on turn 3. Every engine hit
the 192-token cap on turn 2. These are direct answers with a fixed
history, one run per configuration. Decode times varied between runs.
Use more rounds and separate reasoning workloads before generalizing.

## Reuse packed conversions in Chapel matrix projections

On M1 Max on 2026-12-28, CFabric `bb7819514` extended the aligned
single-token BF16 conversion to batched projections. Split each pair of
32-bit words once per weight vector, restore column order and reuse the
four FP32 values across the live inputs. Keep the unaligned fallback.
With 16 inputs and the 24 GPT-OSS QKV and output projections, the new
conversion won 16 of 16 warm comparisons. Median GPU time fell from
22.39 to 18.54 ms. Unrolling by four increased it to 41.19 ms.

CFLLM `83987cb` shifted MXFP4 nibbles before masking so both halves
use the same magnitude and sign masks. No changes to stored weights or
allocation sizes were needed. The fixed-expert comparison won 12 of
16 pairs (8.72 to 8.39 ms). In 12 alternating full-model pairs of
12 greedy steps, median wall time fell from 27.14 to 25.45 ms/token
with eight wins. Timing varied across pairs. All final logits matched.
The combined BF16 and MXFP4 variant reduced median 16-token prefill
with one final prediction from 171.29 to 164.83 ms over 12 pairs.

## Measure the entire greedy winner reduction

Two GPU-only prototypes fused the full vocabulary projection with
local selection and reduced score/ID pairs in a final GPU dispatch.
One used threadgroup logits, the other four private logits per SIMD
group. Both returned the reference winner and score on the tested inputs.
With 1,024 threads, the first took 3.174 ms versus 3.168 ms for the
existing GPU passes (six wins in 16). The best median for private
storage was 4.904 versus 4.926 ms (five wins in 12). The runs measured
GPU time only. The existing final CPU selection took about 11 µs in
the earlier trace. Neither result justified replacing the production
head or retaining a second serving path.

## Charge failed speculation to the width that ran

The [coding comparison](../parallelism.md#compare-coding-turns) uses
the greedy conversation as the common history. A separate traced run
of the same 12 direct prompts produced the following costs, including
drafting and rejected work through command completion. A correction
is a useful prediction. Every generated token matched the earlier
adaptive run with the original drafter in the local replay check.

| Rows | Calls | Useful predictions | Rejected rows | ms per useful prediction |
|---:|---:|---:|---:|---:|
| 1 | 365 | 365 | 0 | 30.12 |
| 2 | 65 | 108 | 22 | 26.78 |
| 4 | 77 | 269 | 39 | 21.77 |

These widths ran on different histories. They reflect selection by
the drafter and cannot establish the best width at every position.
The narrow fallback only triggers if a wider check is cooling down
and a narrower width has saved time. It did not trigger in this trace.

## Keep partial prompt batches together

On M1 Max on 2026-12-28, GPT-OSS prefill used to split 14 remaining
tokens into groups of 8, 4 and 2. Passing all 14 through the layers
together gives the Chapel attention projections four neighboring
input blocks and lets expert pairs span the old boundaries. Only the
last prompt row needs the vocabulary head. Speculative verification
already shares its head weights across up to four live predictions.
The single-token path is unchanged.

The [tail comparison](../parallelism.md#how-to-measure) used a fixed
128-token lookup prefix and every affected length (5–7 and 9–15).
With one cold pair discarded per length, the single pass won 36 of 40
pairs. Summed elapsed time fell from 7.424 to 6.695 seconds (9.8%).
For 14 tokens the median fell from 248.7 to 220.2 ms. Every paired
final logit matched byte for byte. The benchmark excludes the common
prefix, startup and generation. It ran on CFLLM `d3e05b6` with the
prefill patch and CFabric's existing four-input projection kernels.

Compiling separate QKV and output pipelines for ten extra widths would
add 20 pipelines. Two shared pipelines take the live row count once per
command. The common widths retain their existing specializations.
The new setup cost was not isolated from other startup work.

## Separate GPU execution from CPU wake time

On 2026-12-28 on M1 Max, the [fixed C prompt](../parallelism.md#measure-full-decode)
gave 44.35 tokens/s for mapped CFLLM and 27.38 for Ollama GPT-OSS 20B.
These are medians over six warm trials per engine, run separately with
the Metal reservation. Both used the same local weights, 30 prompt tokens
and a 65,536-token context limit. CFLLM timed 32 greedy forwards after
the first prediction. Ollama used raw `/api/generate` with the same
Harmony prompt ending in the final channel, temperature zero and
`num_predict=33`. Its rate uses reported eval count over eval duration.
The timing boundaries differ and generated sequences were not compared.
This short test cannot predict complete chat latency.

In a separate trace of 192 warm single-token forwards, GPU execution
accounted for 96.4% of summed forward time. Mean times in milliseconds
were 0.215 encoding, 0.398 from submission to GPU start, 22.840 on GPU,
0.218 waking the CPU and 0.016 selecting the winner. Removing wake time
alone could save less than 1% here.

The four active experts per layer account for 1.269 GB of weights per
token, attention projections 1.274 GB and the BF16 head 1.158 GB.
Together that is 3.701 GB or about 162 GB/s at the mean GPU time,
assuming one read per weight. This estimate excludes KV, intermediate
buffers and cache effects. It does not measure physical bandwidth.
Test weight reuse across verified tokens in the dense projections too.

## Measure expert packing through full decode

On 2026-12-28 on M1 Max, packing GPT-OSS MXFP4 weights by lane let
each lane fetch four rows together. Grouping scales separately and
permuting bytes at setup preserved FP32 operation order. Both layouts
still need 1,269,043,200 logical weight bytes per token across 24 layers
with four selected experts. This is a payload count, not measured DRAM traffic.

With fixed expert IDs across all layers, median gate/up and down time
fell from 502 to 411 µs per layer. Packing won 19 of 24 paired samples.
With real routing, warm median decode time rose from 23.73 to 25.58
ms/token. A separate run in reverse order measured 25.81 mapped and
26.39 packed. All 201,088 logits matched byte for byte after prefill
and each of 32 greedy steps.

We removed packing and kept mapped weights. In the mapped-first run setup took
4.27 s mapped and 11.30 s packed. Packing replaces mapped expert views
with 9.46 GiB of owned buffers while source pages can still be resident.
The [full decode benchmark](../parallelism.md#measure-full-decode) remains
available for checking future changes.

## GPT-OSS 20B on Apple M1 Max

On 2026-12-28 we compared CFabric `255f92a55` Chapel kernels on the
same mapped GPT-OSS 20B GGUF. CFabric emits Metal Shading Language.
The [Metal loader](../../src/kernels/gptoss-metal.h) compiles that source
in process with `newLibraryWithSource`. The normal build needs no
standalone Metal compiler. Offline AIR inspection is a separate step.

### Count both sides of the dot product

For four products at one column, sharing one FP32 activation across
four BF16 weights takes 4 + 4 × 2 = 12 logical input bytes. Sharing one
BF16 weight across four FP32 activations takes 2 + 4 × 4 = 18 bytes.
Caches and load coalescing affect the actual memory traffic.

We tried the second layout for four-token Q/K/V and attention output.
It also needed temporary storage and a scatter back to token order.
All four projections matched the existing outputs bit for bit. Across
eight alternating pairs of 100 dispatch sequences on layer zero, the
median GPU time rose from 618 µs (555–765 µs) to
735 µs (612–975 µs). We kept the original layout. This comparison measures the
whole change, including the scatter.

### Specialize the vocabulary projection

The [Chapel vocabulary kernel](../../src/kernels/gpt_vocab.chpl) takes
one 2,880-element FP32 state and 201,088 contiguous BF16 rows. CFabric
tiles four rows per SIMD group and accumulates in FP32. The Metal grid
interleaves token groups that read the same weights. Each token gets
one contiguous output slice. This removes zero bias and residual inputs
from the small batches and the separate four-token winner layout.

GPU time in milliseconds per projection, median and range across six
rotating runs of eight dispatches each, including the first run.

| Tokens | Previous | Specialized |
|---:|---:|---:|
| 1 | 5.00 (3.46–5.45) | 4.41 (4.15–6.03) |
| 2 | 10.66 (9.09–11.99) | 7.70 (6.46–10.78) |
| 3 | 14.33 (13.74–23.93) | 12.40 (10.68–16.99) |
| 4 | 20.63 (18.02–27.07) | 16.57 (14.73–17.89) |

A later regression run reversed the result at widths two and three.
The specialized kernel took 7.32 and 10.35 ms against 5.40 and 8.47 ms.
Check the device and workload before assuming a win.

### Measure the full decoder separately

We alternated the old and new vocabulary paths in one process. Each
sample ran 12 forward passes from position zero with a 2,048-token
context, using the first one or all four IDs from `[42, 17, 81, 39]`
at each step. After discarding one warmup pair, six pairs gave these
median rates and ranges. Every predicted ID matched.

| Rows per pass | Previous rows/s | Specialized rows/s |
|---:|---:|---:|
| 1 | 37.73 (28.58–38.81) | 38.91 (30.72–42.72) |
| 4 | 44.04 (42.71–44.51) | 43.56 (41.86–45.51) |

The spread exceeds the median differences. These runs show no clear
overall speedup. They measure evaluated rows and exclude tokenization,
acceptance, streaming and completion replay.

### Repeat the checks

With the GGUF linked at `build/models/gpt-oss-20b.gguf`, run
`make check-gpt-oss-metal` for a warmed timing sample and equality of
every logit at widths 1–4. The [test](../../tests/gptoss-metal.m) maps
the old four-token layout back to logical token and row indices.
Run `make check-gpt-oss-verify` to compare greedy continuations after
each rejection length at positions 0 and 127 and test KV growth.
Use the [engineering checklist](MUST.md) and [review notes](DONT.md)
when adding measurements for another device.

## Batch causal attention up to the next boundary

The M1 Max expert experiment tried unrolling the 90-block MXFP4 loop
and peeling its final two blocks. The tested first-layer outputs agreed
bit for bit. No variant gave a consistent improvement across runs, so
the expert loop stayed unchanged.

The [decoder](../../src/models/gptoss-metal.m) can schedule several
queries together when their key/value writes occupy distinct free slots.
Each query still needs its own prefix length. At position 127, for
example, the first query sees 128 keys. The next global query needs a
second chunk, and the next local write starts a new bank. Split the
batch before either event. For global layers, limit concurrent rows to the number that
fit the existing partial reduction buffer.

A four-row batch entirely within the first 128 positions now needs one
rotary and one attention dispatch per layer, down from four of each.
We compared the same kernels with the row count forced to one and with
batching enabled. Each pass evaluated 12 four-token batches of IDs
`[42, 17, 81, 39]` starting at position zero, with a 2,048-token context
and no vocabulary projection. We alternated order, discarded the warmup
pair and compared the final hidden states byte for byte after every batch.

| Attention schedule | Median prefill rows/s | Range over six runs |
|---|---:|---:|
| One row per dispatch | 44.33 | 34.35–46.41 |
| Up to four rows per dispatch | 46.16 | 42.79–47.61 |

The median rose 4.1%, but only three of six paired runs improved.
The dispatch reduction is reproducible. The throughput change needs
more measurements on an idle device. This test excludes autoregressive
generation and long-context prefill.

The [verification test](../../tests/gptoss-verify.m) checks every
accepted hidden state against serial execution at positions 0 and 127.
Matching the winning token alone can miss an incorrect causal mask.

### Background Neural Engine work

Run `python3.11 tools/bench-apple.py --overlap 8184` with a local GPT-OSS
server. This checks a synthetic 4096 × 2880 Core ML layer against NumPy,
then rotates three policies over three prompts after one warmup. The
[worker](../../tools/ane-project.m) processes four alternating input vectors
through pipes. Its compute plan prefers the Neural Engine. Only results
received during the foreground HTTP request count. Worker startup is
excluded. All 48-token direct answers matched for the same prompt, with
zero completion replay. Each foreground rate includes prefill.

On the M1 Max with server sources at `21af32d` we measured these medians
and ranges in the checked run.

| Worker policy | Foreground tok/s | Background vectors/s |
|---|---:|---:|
| Off | 37.21 (35.23–38.80) | 0 |
| No pause | 37.29 (32.10–38.74) | 310.77 (305.90–319.04) |
| 4000 µs requested pause | 42.24 (39.68–43.66) | 9.09 (8.80–9.10) |

Background timers can oversleep substantially. Measure actual completions.
A preliminary run gave 32.58 tok/s alone and 32.56 tok/s alongside 286
vectors/s. These short samples show overlap and variability. They do
not establish a decoder speedup or a sustainable long-run rate. Repeat
with representative data and watch tail latency and memory pressure.

## Reuse a long prefix after changing the question

Global attention keeps every previous position. Local attention overwrites
one of 256 slots per token while attending to 128. Matching IDs alone cannot restore overwritten
keys and values. The [Metal decoder](../../src/models/gptoss-metal.m)
keeps one additional local snapshot before the last user message's content
when there is an earlier message. For a single long message it targets
the beginning of the last 128-token chunk. Each snapshot now costs up to
12 MiB across 12 local layers. A wrapped snapshot can rewind 128 tokens.

On the M1 Max, two runs of `make check-gpt-oss-verify` evaluated a
five-token suffix in 0.104 s and 0.065 s with 131 cached tokens.
Prefilling all 136 tokens took 2.986 s and 3.088 s respectively.
All 201,088 logits matched byte for byte.
The current test uses a 387-token prefix and also edits the previous
token. This measures avoided prefill work. It says nothing about the
rate of generating new tokens.

## Keep short GGUF strings in the read buffer

Skipping tokenizer strings with one seek per entry made metadata scanning
expensive on macOS. Reading up to 256 bytes into reusable stack storage
lets stdio consume the buffered page. For larger strings, seek to the
last byte and read it so that a truncated final value fails the check.

Five alternating pairs of `./cfllm inspect etc/gptoss.toml` on the same
GPT-OSS file printed identical metadata. Median wall time fell from
1.165 s (1.106–1.431 s) to 0.059 s (0.053–0.059 s) with buffered short
reads. This covers CLI startup and inspection, excluding GPU setup and
inference. Synthetic GGUF v2 and v3 fixtures exercised empty strings,
255, 256 and 257-byte payloads, longer strings and truncated data.

## Share four weights and four inputs

CFabric `bd0f2e7b1` recognizes the two nested independent loops in
[gpt_batch.chpl](../../src/kernels/gpt_batch.chpl). CFLLM `39ec950`
uses this schedule on Metal for a full verification tile. For 16
products at a given column, four BF16 weights and four FP32 activations
cost 24 logical input bytes. Four independent four-row dots need 48.
Keep the accumulators local and store directly into token-major logits.
The output shape is batch × rows, even on the scalar fallback.

On the M1 Max we first compared seven tile shapes including the original
schedule. The median four-token vocabulary time fell from 17.19 to
8.95 ms in a standalone GPU prototype. Each sample repeated the same
weights four times. Every logit matched. For the integrated compiler
path, `make check-gpt-oss-metal` compares the results with the older
transposed reference. Use `make check-gpt-oss-verify` to test rejection,
KV rollback and continued generation.

On server sources at `6367f1f`, the full forward-pass comparison ran
eight four-row steps with vocabulary selection on IDs [42, 17, 81, 39].
We alternated order and discarded a warmup pair. Median evaluated rows/s
over six pairs were 40.98 (37.55–43.88) with independent projections
and 40.71 (38.26–44.22) with the tile. The tile won four pairs. These
rates count evaluations, including rows a verifier could later reject.

A separate in-process test alternated the schedules on the three low-effort
[benchmark prompts](../../tools/bench-gpt-oss.sh) after one warmup. All
725 completion IDs matched, including reasoning. No completions replayed.
Times include prefill with 14 of 33 prompt tokens cached.

| Starting number | Completion tokens | Independent (s) | Tiled (s) |
|---:|---:|---:|---:|
| 1 | 135 | 4.618 | 4.239 |
| 2 | 259 | 11.913 | 7.963 |
| 3 | 331 | 11.275 | 9.818 |

This gives 26.07 and 32.92 completion tok/s on a busy machine. Each
schedule produced 237 visible tokens. The second prompt accounts for
most of the difference. Repeat on an idle device before generalizing.

The native ARM64 path also benefits from hoisting both row offsets.
With CFabric `ec946043d`, `make inspect-chapel` shows eight vector FMA
chains in `gpt_batch.s`. A CPU-only 4 × 64 × 2880 test took 44.47 µs
per call against 1202.11 µs before the change (1000 calls, process CPU
time). Use `make check-chapel-reference` to compare against upstream
Chapel on both offset rows and tails. GPU generation does not use this
CPU dot loop.

## Fuse normalization with expert selection

The [Metal router](../../src/kernels/gptoss.metal) computes RMS scale
once, writes the 2,880 normalized FP32 values to threadgroup memory for
32 router dots, and stores the same values for the expert projection.
This removes one dispatch in each of 24 layers. The row costs 11,520
bytes of threadgroup memory. Compare normalization at equal threadgroup
widths because the width determines the reduction order.

On the M1 Max we alternated the separate and fused paths, cycling through
all 24 layers ten times per sample. After one warmup pair, seven pairs
gave the following median GPU times per layer and ranges in microseconds.

| States | Separate | Fused |
|---:|---:|---:|
| 1 | 18.96 (18.45–20.86) | 16.36 (13.45–19.87) |
| 4 | 22.53 (18.76–24.82) | 13.11 (12.57–21.45) |

For a fresh greedy decode, we started at token ID 42 and fed each
prediction into the next of 24 single-row passes. We bypassed drafting,
prompt reuse and completion replay. After one warmup pair, eight pairs
gave 32.03 tokens/s (20.44–36.01) separately and 33.38 (28.33–37.42)
fused. All predicted IDs matched. Five pairs favored fusion. The full
decoder result was more variable than the routing measurement.

## A spare state can save weight reads

The [four-state Chapel kernel](../../src/kernels/gpt_batch.chpl)
shares each weight vector across four states. The decoder already owns
four input and output slots. With three live states it can compute the
spare row and omit it from winner selection. This is safe because each
state has an independent accumulator and the spare output stays inside
the allocation. The [Metal test](../../tests/gptoss-metal.m) fills the
unused state with NaNs and compares all 603,264 active logits.

Two M1 Max runs compared the previous three-state projection with the
four-state tile. Each run used one warmup pair and eight alternating pairs
of eight dispatches. Times are milliseconds per projection.

| Run | Three independent states | Four-state tile |
|---:|---:|---:|
| 1 | 30.31 (25.45–38.32) | 18.17 (16.51–23.89) |
| 2 | 12.27 (11.66–19.34) | 8.42 (7.90–14.30) |

The tile won every three-state pair despite large shifts in device
throughput. At two states it won only three pairs in the second run.
Keep the independent path for one and two states. Count only live
predictions when reporting verification throughput.

## Compare prefill and generated tokens separately

We rebuilt CFLLM `a6b83e3` in isolation on the same M1 Max, including the
batched attention, fused router, and three- and four-state vocabulary
tiles. With the local GPT-OSS 20B GGUF and no background projection worker,
`./tools/bench-gpt-oss.sh --only 18184` gave these results after warmup.
Each request reused 14 of 33 prompt tokens and no completion tokens.
The benchmark checked all three answers.

| Start | Total completion tokens | Visible | Accepted / proposed | HTTP seconds | Decode tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 135 | 79 | 55 / 63 | 4.057216 | 36.31 |
| 2 | 259 | 79 | 111 / 121 | 7.496494 | 35.76 |
| 3 | 331 | 79 | 55 / 72 | 9.846930 | 34.62 |

Divide the count by summed wall time (21.401 s). Including reasoning
and control tokens gives 33.88 completion tok/s. The user received
237 visible tokens, or 11.07 tok/s. The earlier 46.16 prefill rows/s
measured a different operation. When comparing agents' runs, record
the checkout, competing GPU workloads, sampling settings, cache hits
and the numerator and denominator for each reported rate.

## Revisit attention when the compiler changes

The earlier M1 Max experiment shared a weight row across four inputs
and needed a scatter. The [Chapel matrix kernel](../../src/kernels/gpt_batch.chpl)
now shares four weight rows across four states and writes token-major
results directly. For 16 products at one column, the tile loads four
FP32 activations and four BF16 weights, or 24 logical bytes. Running
the four-row projection separately for each state would load 48 bytes.

The [Metal path](../../src/kernels/gptoss.metal) applies Q/K/V biases
in one subsequent dispatch and the output bias and residual in another.
These passes preserve the order of addition without depending on which
lane CFabric assigns each store. They reuse the existing output buffers.
Only active states receive bias and enter attention. An unaligned BF16
matrix falls back to the original packed vector path.

### Projection time and full prefill

On the M1 Max we alternated the previous and tiled paths for eight pairs
after one warmup pair. The projection benchmark cycled through the 24
layers twice per sample and included both bias passes. GPU times below
are medians and ranges in microseconds per layer for Q/K/V and output
together. The tile won all eight pairs at each width.

| Live states | Previous | Four-by-four tile |
|---:|---:|---:|
| 3 | 455.28 (383.55–591.05) | 330.16 (292.56–423.21) |
| 4 | 480.30 (401.71–642.59) | 290.31 (240.69–358.68) |

The full decoder processed 12 successive batches starting at position
zero, with the first three or all four IDs from `[42, 17, 81, 39]` and
a 2,048-token context. The harness compared every final hidden state
byte for byte. It excluded prompt caching, tokenization and vocabulary
selection. Median prefill rates and ranges are in live rows per second.

| Live states | Previous | Four-by-four tile |
|---:|---:|---:|
| 3 | 48.20 (42.28–51.35) | 51.73 (47.29–53.53) |
| 4 | 48.83 (38.20–61.33) | 59.25 (50.36–67.25) |

Seven of eight pairs improved at each width. These short-prompt rates
do not establish a gain for single-token decode or long contexts.
Run `make check-gpt-oss-metal` for direct comparison with independent
projections, including a NaN-filled spare state. Run
`make check-gpt-oss-verify` to check the resulting state across local
cache wraparound and draft rejection.

## Prepare fixed Metal bindings once

The [GPT-OSS decoder](../../src/models/gptoss-metal.m) used to construct
458 pointer keys and look up their Metal buffers for each single-token
pass. It now creates the mapped views at setup, retains them in argument
tables and binds each fixed group with one call. This moves view creation
from the first forward pass to setup. The tables retain the views without
copying the GGUF weights.

Two inputs still change during generation. The final normalization reads
the last prompt row during prefill and starts at row zero for verification.
Global KV buffers can move when the cache grows. Set the normalization
offset on every prediction and bind the current KV buffers at dispatch.
The [verification test](../../tests/gptoss-verify.m) switches between
these two prediction modes and checks the value written beyond the
original 1,024-position allocation.

On the M1 Max we alternated the old and prepared paths in one process
using the same mapped views. Each trial started at token 42 and fed
24 greedy predictions back one at a time, without prompt reuse, drafting
or completion replay. After one warmup pair, eight pairs gave these
medians and ranges. Each hidden state and generated ID matched exactly.

| Measurement | Previous | Prepared |
|---|---:|---:|
| Command encoding, ms/token | 0.270 (0.246–0.515) | 0.123 (0.112–0.375) |
| Fresh decode, tokens/s | 35.31 (16.60–37.77) | 35.23 (14.40–37.01) |

The encoding timer ran from command buffer creation through the end of
encoding, before commit. Encoding took less time in every pair. Full
decode included GPU execution and synchronization and showed no clear
throughput change. Measure setup separately when comparing cold starts.

## Share four rows in the MXFP4 expert projection

The [expert kernel](../../src/kernels/gptoss.metal) reads the GGUF's
17-byte blocks in place. Each lane loads eight FP32 activations and
applies them to four adjacent rows, up from two. This halves the logical
activation loads in each projection. The number of weight bytes and the
per-row arithmetic order stay the same. Keep packed loads for the bias
vectors since their mapped addresses can lack 16-byte alignment.

On the M1 Max we first tried reconstructing unaligned words from aligned
loads, expanding bytes to individual shorts, and two lookup tables. None
beat the packed bit masks consistently. Widening the row tile won all
30 alternating pairs on layer zero. Median GPU time fell from 777 to
648 microseconds for gate, up and down together, with 16 repeats per
sample after one warmup pair. The mixed outputs matched byte for byte.

We compared two and four expert rows on top of CFLLM `4573389`. Each
sample ran 12 forward passes over all 24 layers, starting at position
zero with the first one or all four IDs from `[42, 17, 81, 39]`. Each
pass predicted every row and fed the results into the next pass. After
one warmup pair, eight alternating pairs gave the following medians
and ranges. Every final hidden state and prediction matched exactly.

| Work per pass | Two expert rows | Four expert rows | Pairs faster |
|---|---:|---:|---:|
| One greedy token, tokens/s | 35.25 (28.19–38.23) | 40.02 (31.59–41.62) | 7/8 |
| Four inputs, evaluated rows/s | 43.35 (22.43–50.76) | 48.76 (29.89–57.16) | 8/8 |

The four-input run measures verification capacity. For actual generation
we ran `tools/bench-gpt-oss.sh --only 18184` on the same base with the
four-row change, including packed bias loads. Three checked requests
reused 14 prompt tokens each and zero completion tokens. The 725
completion tokens took 20.939 seconds over HTTP, or 34.62 tokens/s
including reasoning. The 237 visible tokens arrived at 11.32 tokens/s.

## Share KV loads across query heads

GPT-OSS has 64 query heads and eight KV heads. Eight adjacent queries
read the same keys and values. The [Metal kernel](../../src/kernels/gptoss.metal)
loads each key vector and value channel once per group, while keeping
each query's dot product, attention sink and softmax independent. The
partial output layout stays the same. Eight heads use 6,400 bytes of
threadgroup storage, up from 800 for one head.

At short lengths, grouping all eight heads leaves too few groups to
occupy the GPU. Use one query head per group through 128 positions,
two through 512, and eight beyond that. The local ring always uses
the single-head path. Run `make check-gpt-oss-metal` to compare the
partial sums, peaks and masses across four distinct causal rows, and
to check the merged output up to 131,072 positions.

### Attention time

On the Apple M1 Max we rotated one, two, four and eight heads per group.
After one warmup, eight samples per length gave the following GPU times
in microseconds per global layer including the merge. Each sample ran
`min(160, floor(131072 / positions))` repetitions on synthetic FP32
queries, keys, values and sinks. All merged outputs matched the previous
kernel byte for byte.

| Positions | Previous median (range) | Selected median (range) | Heads per group |
|---:|---:|---:|---:|
| 256 | 18.55 (17.55–20.19) | 12.98 (12.60–16.54) | 2 |
| 512 | 33.89 (32.85–44.89) | 24.37 (20.62–31.37) | 2 |
| 1,024 | 68.94 (56.48–81.10) | 34.61 (26.63–40.21) | 8 |
| 4,097 | 240.00 (202.85–283.59) | 97.64 (96.26–99.42) | 8 |
| 16,384 | 1,264 (1,180–1,469) | 399 (393–534) | 8 |
| 131,072 | 11,967 (9,883–13,514) | 3,451 (2,827–4,262) | 8 |

### Greedy decoding with different prefix lengths

We compared the previous kernel and `a5eb153` in the same process, with
drafting and completion replay disabled. Each trial ran 12 single-token
forward passes and fed each prediction into the next pass. After a warmup
pair, eight alternating pairs gave these medians and ranges in tokens/s.
All final hidden states and predictions matched exactly.

| Starting prefix | Previous | Grouped | Pairs faster |
|---|---:|---:|---:|
| Empty | 35.83 (32.73–37.44) | 36.24 (32.01–39.33) | 7/8 |
| 2,048 README tokens | 34.06 (23.15–37.78) | 31.56 (28.86–40.10) | 2/8 |
| 16,384 synthetic positions | 22.36 (19.69–25.38) | 28.35 (25.07–47.83) | 8/8 |

The synthetic case repeated a real 128-position KV block across the
global cache. It measures the cost of a long scan without paying for
16K prefill. The README case used actual prefill, with its time excluded
from decode. Both paths restored the same local KV ring before each
trial. Short-context timings varied enough to warrant a second test.

For the repeat with 2,048 README tokens, both paths evaluated the same
input at each position before advancing. We alternated which path ran
first on every token. After one warmup, 12 trials of 24 tokens gave
20.17 tokens/s (14.30–33.79) previously and 21.96 (15.18–31.50) grouped.
The grouped kernel won 10 of 12 pairs and all hidden states and IDs
matched. The two 2K runs disagree on throughput, so the more consistent
finding is the reduction in GPU time for the attention operation.

## Match the Chapel tile to the live batch

CFabric `4767bd579` specializes the nested loops in
[`gpt_batch.chpl`](../../src/kernels/gpt_batch.chpl) for one through
four inputs. CFLLM `cc2d287` uses Metal function constants to select
the two-, three- and four-input variants at pipeline creation. A single
input still uses the dedicated linear and vocabulary paths. Rebuild the
compiler and regenerate `build/gpt-batch.metal` together. An older
compiler can fall back to a different dot reduction order at short widths.

The [Metal tests](../../tests/gptoss-metal.m) compare each live Q, K, V,
output and vocabulary projection to independent Chapel calls. Fill
absent inputs with NaNs and check the unused output slots too. Comparing
only live predictions would miss a write to the previous spare row.

On an M1 Max we first compared the vocabulary kernels on all 201,088
rows. Ten rotating trials of three dispatches after warmup gave median
times of 7.93 ms for two independent inputs and 4.41 ms for the two-input
tile. Three inputs took 5.28 ms padded to four and 4.87 ms directly.
Every active logit matched.

We then measured all 24 layers together on CFLLM `0aafa86`, alternating
the old and new batch schedules in the same process. Each sample ran
eight forward passes from position zero. Start with the first two or
three IDs of `[42, 17, 81]`, predict every row and feed those predictions
back into the next call. Every final hidden state and prediction matched.
The table reports median evaluated rows/s and ranges across eight pairs
after one warmup pair. Actual decoding also depends on draft acceptance.

| Inputs | Previous | Exact width | Pairs faster |
|---|---:|---:|---:|
| 2 | 39.49 (31.77–46.11) | 45.23 (42.94–52.62) | 7/8 |
| 3 | 44.59 (38.23–50.31) | 48.81 (45.38–57.82) | 8/8 |

## Compare the same checked answers over HTTP

We ran CFLLM `cc2d287` with CFabric's Chapel tiles from `4767bd579`
and Ollama on the same M1 Max using the local GPT-OSS 20B weights.
Each round used temperature zero and one warmup followed by three
requests for 40 integers. We checked every answer after removing
whitespace. We ran the servers separately to limit memory use. These
are sequential measurements on a shared machine. The chat templates,
reasoning lengths and formatting can differ.

Reproduce the low reasoning rounds with
`./tools/bench-gpt-oss.sh --only 8184` for CFLLM and
`./tools/bench-gpt-oss.sh --only 11434` for Ollama. The direct CFLLM
rounds use `./tools/bench-gpt-oss.sh --direct 8184`, which starts in the
final channel. CFLLM reused 14 of 33 prompt tokens in low mode and
6 of 28 in direct mode. No CFLLM completion was replayed.

Each round rate divides three requests' completion tokens, including
reasoning and control tokens, by the sum of their HTTP durations. The
aggregate includes every measured request. Warmup is excluded.

| Server and effort | Tokens per round | Seconds per round | Aggregate tok/s |
|---|---:|---|---:|
| CFLLM low | 725 | 30.115, 18.817, 18.069, 18.869 | 33.77 |
| Ollama low | 397 | 16.427, 17.741, 15.266, 15.753 | 24.36 |
| CFLLM direct | 357 | 8.298, 7.982 | 43.86 |

The first two CFLLM prompt passes in the first low round took 3.528
and 2.894 seconds. Later low rounds took 0.217–0.329 seconds per prompt.
A higher completion rate can still mean waiting longer for the answer.
Compare the wall times too. The fastest single CFLLM direct decode
reached 54.87 tokens/s after prefill. Across the six direct requests,
708 visible tokens took 16.280 seconds, or 43.49 visible tokens/s.

### Experiments we left out

- Sharing eight MXFP4 rows across activation loads increased median
  layer-zero time from 378 to 606 microseconds in 18 rotating trials
  with 32 repeats per sample. All mixed outputs matched. Combining the
  gate and up loops at width four also slowed the projection.
- ARM64 disassembly shows the BF16 matrix loop using `shll`, `shll2`
  and vector `fmla`. The Metal AIR still has local accumulator arrays
  and a call to the matrix helper. Those instructions alone cannot
  establish a hardware spill. Forcing the helper inline or expanding
  the accumulator loops by hand gave inconsistent results across
  widths in 12 rotating trials. Keep the structured Chapel loops.

## Batch local attention after the first window

With one bank, writing the next four keys could erase three keys that
the first query still needed. With two 128-slot banks, each query reads
the current bank through its own position and the previous bank after
that. This preserves the reduction order. Rejected drafts remain ahead
of the next query and need no CPU rollback. The live ring and two
snapshots together cost an extra 18 MiB at full capacity.

Run `python3 tools/bench-gpt-decode.py --check cfllm` against a local server on
port 8184, or use `ollama` for port 11434. Use one resident engine at
a time. Loading both 20B instances on the 32 GB M1 Max caused a Metal
allocation failure. Each run checks streamed answers with low reasoning
effort and reports the first nonblank visible text and total time.

In one sequential comparison at 65,536 context, changing service 23's
region in a 309-token prompt reused 192 tokens instead of zero. Prefill
fell from 3.176 to 1.497 seconds and total time from 3.835 to 2.190.
Both generated 39 tokens and returned the changed region. The fresh
lookup took 3.867 and 3.149 seconds respectively, versus 2.055 for
Ollama with its own chat template. Short requests also varied between
runs, so these timings cannot isolate the kernel speedup.

## Measure resumed chat in the client

Run `python3 tools/bench-pmai.py PORT` against one resident server at a
time. Keep the system message, prompts, tools, effort and reading pause
fixed. Check client time to first token, total wait, actual cached input
and server decode separately. With hidden generation, pmai can divide
completion tokens by the entire request duration. With streamed reasoning
or a direct answer, it can use the interval between streamed tokens.

One sequential M1 Max run with GPT-OSS 20B, low effort and a four-second
pause unless indicated gave these seconds to the first token observed
by pmai. The client included its working directory and shell instructions
even with tools off. Keep the directory fixed across runs.
CFLLM had started listening before timing began. Ollama loaded its weights
on the first request. The client can observe a reasoning token before
the answer when the server streams reasoning.

| Server | Turn 1 | Turn 2 | Turn 3 | Turn 3 total | Turn 3 cached / input |
|---|---:|---:|---:|---:|---:|
| CFLLM | 6.41 | 3.28 | 4.13 | 5.62 | 291 / 461 |
| CFLLM with `--warmup` | 3.09 | 2.69 | 0.81 | 2.09 | 440 / 461 |
| CFLLM with `--warmup`, client `--pause 0` | 2.75 | 2.43 | 3.52 | 5.09 | 311 / 461 |
| Ollama | 6.29 | 0.88 | 1.15 | 6.06 | 375 / 569 |

All three CFLLM runs generated 103, 183 and 84 tokens. Preparing
the visible history while idle cut turn three's uncached input from 170
to 21 tokens and prompt time from 3.408 to 0.439 seconds. Startup warmup
took 4.827 seconds outside the timed requests. Answers and chat templates
can differ, so use repeated trials before drawing a throughput conclusion.
Compare interrupted preparation with a fresh prefill and check all logits
after a history edit. Never carry hidden reasoning into a visible turn.

## Check expert scheduling on real token sequences

Interleaving the Metal gate and down threadgroups across tokens lets
nearby groups read the same weight rows when the router picks the same
expert. On the M1 Max, repeating IDs `42, 17, 81, 39` for 64 positions
favored interleaving in four warm rounds. Median prefill throughput rose
from 55.41 to 58.86 tokens/s. Repeated inputs can favor expert reuse.

We then alternated the schedules on the 309-token lookup from
`tools/bench-gpt-decode.py`, clearing the prompt cache before every pass.
All 201,088 logits matched byte for byte. The first two warm pairs
took 5.551 vs 5.591 seconds and 5.476 vs 5.467 seconds (original first).
During the remaining pairs wired memory grew from about 16 to 27 GiB
and baseline times almost doubled. Exclude those pairs from performance
claims. Keep the original schedule until representative prompts show
a repeatable gain with stable memory use.

## Profile vocabulary and expert reuse

Use `make profile-decode VOCAB=32768` on an otherwise idle Metal device.
This M1 Max experiment alternated full and reduced scoring at each
position on five direct prompts in English, C, Spanish, Chinese and
Arabic. Each pair used the same input and KV position. The full answer
determined the next input. Each case measured 64 predictions following
the first token. The profiler checks that retaining the router and
neuron buffers leaves all four rows of full logits unchanged.

| Output rows | Full tok/s | Reduced tok/s | Fixed prefix misses | Prompt-aware misses |
|---:|---:|---:|---:|---:|
| 32,768 | 41.59 | 48.12 | 79 | 59 |
| 65,536 | 35.96 | 40.01 | 43 | 31 |
| 131,072 | 35.42 | 37.71 | 13 | 7 |

Rates divide all 320 steps by their summed forward time. Compare within
a row because device speed varied across runs. Each miss means the
selected greedy ID differed from the full head. A fixed prefix also kept
the control tail. BPE rank is a rough frequency proxy. Adding prompt
pages helped, especially when a prompt reused uncommon words. For the
32,768-row run, the misses by case were 10, 5, 11, 17 and 16 respectively.
This only measures next-token agreement on those particular prompts.

Keep channel names such as `analysis` and `final` even when the tokenizer
stores them as ordinary pieces. Without them, the 32,768-row pmai run
silently skipped reasoning. After reserving their pages, the five-case
run measured 39.76 versus 45.87 tok/s and still had 59 misses. A separate
three-turn pmai conversation with low effort, four seconds between turns,
`--warmup` and `--vocab 32768` generated 6, 26 and 18 reasoning tokens.
On the third turn, the server decoded at 48.36 tok/s and delivered 27.16
visible tok/s end to end. The client reported 38.78 completion tok/s.

Per layer the eight busiest experts out of 32 accounted for 62.87% of the
selected slots. Consecutive tokens shared 44.08% of expert selections.
Only 1.87% of the gated activations had absolute value below 0.001 and
no complete 32-value block satisfied that threshold. These samples
support investigating locality across shared experts. They give little
reason to skip contiguous activation blocks. Keep all selected experts
and FP32 activations in the exact path.

## Separate GPU execution from CPU waits

The [parallelism audit](../parallelism.md) compares ordinary command
buffers with Metal timestamp samples from separate compute passes.
On a tokenized service lookup, a four-row interior prompt tile took
57.94 ms wall time. The host waited 57.78 ms, yet the GPU ran 57.40 ms.
The median per-trial wall time outside GPU execution was only 0.68 ms.
Adding the wait to GPU time would count most of the pass twice.

The split passes identified expert gate/up and down projection as the
first place to look. They represented 73.69% of sampled prompt work and
47.71% of single-token decode at position 256. All 105 instrumented
passes matched normal final states and live logits exactly. Splitting
passes changed GPU duration, so report ordinary wall time separately.
The 1,024-token test context also limited attention scratch enough to
split three- and four-row queries. Record both configured capacity and
actual position before comparing widths.

## Short copied phrases need less verification

A four-token suffix often predicted one more token and then diverged.
The Chapel predictor now checks one guess for matches of four through
seven tokens. At eight tokens it can use the full tile. Arithmetic
progressions retain their independent test. A mismatch still returns the
target's correction. The vocabulary and reasoning settings stay fixed.

On the M1 Max we alternated the original and shorter guesses for four
rounds per case using the [checked prompts](../../tools/bench-gpt-decode.py).
Each case started with its own warmup. We reused prompt KV, cleared
completion replay, used low reasoning effort and checked every generated
ID against the warmup. The 16 generations per policy took 32.790 s
before and 31.036 s after. This excludes fresh prefill and HTTP delivery.

| Median seconds | Full guesses | Short-match policy |
|---|---:|---:|
| Code | 3.834 | 3.396 |
| Extract | 2.360 | 2.402 |
| Lookup | 0.963 | 0.929 |
| Edited lookup | 0.980 | 1.003 |

The aggregate improvement came mainly from the code task. Verify width
and acceptance on longer conversations before generalizing the threshold.

## Pair gate and up work by expert ID

Two rows in a tile can select the same expert in different rank slots.
A mask records which rows selected it. Pair the first occurrence with
the second and the third with the fourth. The earlier row unpacks each
MXFP4 weight once for both inputs and writes both original rank slots.
Unpaired rows keep a single accumulator per output. The down projection
still mixes in rank order. Single-token decode skips the matching work.

In six warm rotating trials on a 309-token lookup, the prototype that
paired across all live tokens beat independent projection five times.
Median fresh prefill was 4.603 s versus 4.928 s. Pairing adjacent tokens
only took 4.638 s. All logits matched. Use the [comparison
command](../parallelism.md#how-to-measure) to retest the production
kernel with the local compiler and GPU.

The separate experiment with four times as much attention scratch won
five of ten warm pairs at 4,096 positions using repeated KV. Median tile
time was 82.08 ms versus 82.30 ms. Keep the existing allocation and split
rows when scratch is tight.

The isolated build of `ce22683` ran `--compare-experts` at a 65,536
context limit on the M1 Max. With trial zero excluded for both paths,
the paired kernel won three of four alternating rounds. Median time
fell from 4.863 to 4.564 seconds (6.1%). All 201,088 logits matched on
every pass. The last paired run took 5.152 seconds versus 5.021 seconds
independently. This measures fresh prompt processing through the first
prediction, not a complete response or a comparison with Ollama.

## Separate Metal waits from GPU execution after idle time

A four-second pause between messages can be long enough to lose weight
residency on the M1 Max. In one trace the first prompt tile waited
1.194 s from submission until GPU start and executed in 0.049 s.
Measure both intervals. A high KV hit rate alone cannot predict this
delay. Check for other processes mapping the same GGUF, including test
binaries, before collecting timings.

In a separate experiment the same four-token prefill ran twice per
policy after four seconds without inference. The process used the
existing GGUF views (458 allocations, 12.63 GB). With a single initial
residency request, machine-wide wired memory fell by about 12 GiB and
the first batch took 210 and 236 ms. Renewing the hint every 500 ms
gave 53 and 48 ms. Adding the set to the command queue as well gave
58 and 55 ms. No idle inference was needed to renew the hint.

With `--warmup`, the worker sleeps on the listener and refreshes the
hint until `idle_seconds` have passed since GPU work. In a separate
three-second timeout test, one health check per second still allowed
wired memory to fall from 15.8 to 3.7 GiB. The next chat succeeded.
This trades memory for latency. The driver can still reclaim memory.

The first time a conversation grows, retain its opening prompt by
swapping the local KV buffers. The additional snapshot costs up to
12 MiB. Keep the highest written position with each snapshot. A second
small rewind can otherwise read slots overwritten before the first
rewind. Test this with `make check-gpt-oss-verify`. Also check a change
to the next message's role and a partially edited reply. Only an exact
matching prefix with a complete attention window is reusable.

### Compare full-vocabulary chat through pmai

Use [bench-pmai.py](../../tools/bench-pmai.py) with pmai `e8005f45`,
low effort, tools disabled and four seconds between turns. Start
`./cfllm --metal --warmup -p 9999 etc/gptoss.toml` and wait for health
before timing. Leave `--vocab` unset for all 201,088 rows. Run three
fresh three-turn sessions against the same process, then repeat with
the other server running alone. Keep the client's working directory
fixed. The [27 request records](../pmai-full-m1-max.csv) include
startup effects on Ollama's first request. CFLLM startup warmup took
6.30 s before and 6.70 s after, outside request times.

The table covers turns two and three of all three sessions on a 32 GiB
M1 Max with the same GPT-OSS 20B GGUF. Divide the sum of output tokens
by the sum of request seconds, including prefill and hidden reasoning.
Decode is the median backend rate. The sessions ran sequentially, with
no guarantee of identical machine load. The generated Metal batch helper
changed during concurrent CFabric development. Both builds used at most
four rows per tile.

| Server | Follow-up tokens | Seconds | End-to-end tok/s | Decode tok/s | Median first event (s) |
|---|---:|---:|---:|---:|---:|
| CFLLM `d438345` | 642 | 26.84 | 23.92 | 33.51 | 1.52 |
| CFLLM `e334f65` | 642 | 23.63 | 27.17 | 35.36 | 1.11 |
| Ollama | 894 | 40.49 | 22.08 | 25.93 | 0.89 |

CFLLM reused 216 of 234 and 334 of 351 tokens, up from 212 and 330.
Restarting a conversation reused 121 of 122 tokens, up from zero.
For all turns of the two warm sessions, throughput went from 23.65 to
26.67 tok/s. Ollama reached 23.02 tok/s. The templates and generated
answers differ. Ollama can stream reasoning before visible text, so
first events measure different content. Retain the slow requests in
the totals. The last CFLLM reply took 6.60 s despite only 210 ms of
prefill and brought turn three alone to 21.10 tok/s versus Ollama's
21.09. Idle residency cannot prevent a stall during generation.

## Separate prompt width from verification width

Known prompt tokens can share one command buffer across 16 rows while
the Chapel vector projection processes four inputs per block. Only the
last prompt row needs a vocabulary prediction. Keep the four-row bound
for draft verification, its logits and speculative KV writes. Stop each
prompt tile at the next checkpoint. Split RoPE and causal attention at
128-position bank boundaries even when the projection spans the boundary.

On the M1 Max, a rotating 309-token lookup with a 65,536 context limit
and the full GPT-OSS vocabulary took median times of 5.219, 5.003 and
4.835 seconds at maximum widths 4, 8 and 16. The four measured rounds
followed one warmup at each width. Width 16 won all four rounds and all
201,088 final logits matched bit for bit. Reproduce the comparison with
[`--compare-widths`](../parallelism.md#how-to-measure). These timings
measure fresh prefill through the first prediction.

The native SIMD-group matrix experiment changed hidden states on a
96-token sequence despite choosing the same final token. Keep the
vector reduction order for exact inference. Compare every hidden row
and the final logits at both bank boundaries before changing it.

## Align MXFP4 signs before unpacking

For every four packed bytes, place the even and odd bytes in the high
byte of separate 16-bit lanes. The upper nibble's sign then occupies
bit 15 already. Mask it directly and shift only the magnitude. Preserve
the four-element dot order, block exponent correction and FP32 sum.
The [Metal test](../../tests/gptoss-metal.m) checks each of the 256 byte
values in all four byte positions against `gpt_dot`. It isolates the low
and high halves to expose sign and ordering errors.

On the M1 Max, a five-sample stage profile at position 256 attributed
48.6% of measured stage time to gate/up and down together, 26.5% to
dense projections and 15.6% to the vocabulary head. Separating passes
for counters raised median GPU time from 19.18 to 25.59 ms. Use ordinary
command buffers for the comparison.

We rotated six unpacking variants on layer zero with 24 gate/up and
24 down dispatches per sample. Across 36 warm rounds the new masks
beat the old masks 28 times. Median GPU time per combined dispatch pair
fell from 255.49 to 230.86 microseconds. The activations and mixed
outputs matched byte for byte.

For the full check we alternated the two pipeline sets on one mapping
of GPT-OSS 20B after a C bit-counting prompt. Each pass restarted at
the same position and compared all 201,088 logits at every greedy step.
After one warmup each, the new masks won six of eight 24-step pairs
but median wall time including comparison rose from 28.55 to 28.76 ms
per token. In a separate 16-step run they won 13 of 16 pairs and the
medians fell from 27.22 to 26.52 ms. All logits matched. These results
support a small gain with variable timing. They do not measure chat
latency or speculative decoding.

## Widen four BF16 weights from two packed words

CFabric `d28f74f5f` changes the aligned four-row Metal projection used
by single-token QKV, output and vocabulary scoring. Each pair of BF16
weights fits in a 32-bit word. Shift the even values into the high halves,
mask the odd ones in place and restore column order with `.xzyw` before
the FP32 dot product. The reduction order, alignment guard and unaligned
fallback stay unchanged.

On the M1 Max we rotated eight variants over the same mapped GPT-OSS
weights. Each command ran QKV and output projection for all 24 layers
using fixed inputs. Across 24 warm rounds the packed version won all
24 comparisons against the original widening code. Median GPU time
fell from 4.480 to 3.844 ms. A native BF16 pointer took 3.932 ms, while
casting a loaded vector to BF16 took 4.478 ms. The two forms of native
conversion gave different timings despite producing identical values.

For the decode test we rotated three pipeline sets for 24 warm rounds
on one mapping. Each pass restarted at the same prompt and generated
16 greedy steps. All 201,088 logits matched at each step. Median wall
time including comparisons was 29.380 ms per token originally, 29.160
for attention projections alone and 29.145 with the vocabulary change
too. The combined change won 14 of 24 rounds. Treat the whole-model
gain as small and variable. This run excludes prefill and chat delivery.

## Separate Metal scheduling stalls from prompt work

On a 32 GiB M1 Max, a three-token prompt tail at position 707 waited
1.344 s between submission and GPU start, then ran for 110 ms. In a
separate reproduction with two processes mapping GPT-OSS, a one-token
command waited 775.5 ms, including 0.51 ms in commit, then ran for
29.8 ms. The machine had 28,196 MiB wired. These observations implicate
contention. They do not identify the exact cause of the earlier stall.

Run one model at a time. Metal tests and servers launched with
`CFLLM_METAL_BENCH=1` take an exclusive advisory lock before mapping
weights. Ordinary servers take a shared lock. Check other processes
separately. Use `CFLLM_METAL_TRACE=1` to distinguish encoding, queue,
GPU, wakeup and readback. Exclude the two warmup commands and measure
the gap before a command separately because it can contain user time.

In the 12-turn adaptive run below, 2,092 post-warmup commands had a
median queue wait of 0.312 ms and a maximum of 21.37 ms. Peak sampled
wired memory was 17,160 MiB and the system swapout counter stayed flat.
The run without drafts had a 0.323 ms median and 25.32 ms maximum.
A warm model can still take seconds to produce visible text.

## Keep the projection order exact

The eight-row experiment in `make profile-tiles` checks the same eight
tokens at position 256 against serial decoding. On the initial M1 Max
run, medians over six warm rounds were as follows, in milliseconds.

| Operation | Two four-row calls | Eight-row vector | Eight-row matrix |
| --- | ---: | ---: | ---: |
| Prefill without head | 130.23 | 120.92 | 123.37 |
| Predict all eight | 157.58 | 161.01 | 136.08 |

The vector kernels reproduced every state and logit. Matrix accumulation
changed all eight state rows and 1,570,360 of 1,608,704 logits. Maximum
absolute error was 0.00005627. All winners agreed on this sample. Keep
the matrix path in the profiler because a different sum tree can change
a later decision. These measurements preceded sixteen-row prefill and
paired down projection.

On a fresh 309-token service lookup with sixteen-row prefill, alternating
the original down kernel and the paired projection gave warm medians of
4.307 and 3.904 seconds respectively. Paired won three of four rounds
after discarding the cold pair. Every final logit matched. Run
`build/profile-waits build/models/gpt-oss-20b.gguf --compare-down` to
include intermediate writes, ordered reduction and dispatch cost. A
separate unpacking trial using ushort4 took 395.7 ms for twelve decode
steps versus 350.9 ms for the original variant, so we discarded it.

## Time a twelve-turn coding conversation

Use `python3 tools/bench-pmai.py PORT --suite coding` with pmai
`e8005f45`, low effort, no tools, four seconds between turns and a
fresh client home. The [per-turn CSV](../pmai-coding-m1-max.csv) covers
one run per configuration on GPT-OSS 20B. CFLLM used the full 201,088
rows with `--metal --warmup`, exclusive benchmarking and tracing.
The two CFLLM runs used the same build through the adaptive draft change
`8c7e658`, before expanding the projection grid. Disable proposals with
`CFLLM_GPT_NO_DRAFT=1` to retain the same prompt batching and caching.

| Turns 2 through 12 | Output tokens | Request seconds | Output / wall s | Median decode tok/s | Median first stream event with text, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CFLLM | 2662 | 65.79 | 40.46 | 39.47 | 0.798 |
| CFLLM without drafts | 2662 | 78.95 | 33.72 | 33.56 | 0.750 |
| Ollama | 1003 | 48.01 | 20.89 | 25.13 | 0.706 |

Exclude the first request because Ollama loaded its weights on demand.
Request seconds exclude the four-second pauses. CFLLM generated 1,808
reasoning tokens on the follow-ups. Ollama did not report a separate
reasoning count. The two servers use different formatted prompts and
generated different answers. Ollama completed this conversation sooner
even though CFLLM processed more output tokens per second. A first
streamed token may be reasoning on Ollama. CFLLM waits for final text.

Across all twelve turns, CFLLM accepted 793 of 930 proposed tokens and
skipped 64 proposals based on observed cost. The two CFLLM runs matched
on every reply hash, prompt count, cache count, reasoning count and
output count. Total request time was 68.55 s with drafts and 81.55 s
without. Much of the gain came from the final repeated code request
(24.40 versus 35.09 s). Timing changes which guesses run, while the
target decides which tokens to emit. Check all verification lengths,
logits and wrap boundaries with `make check-gpt-oss-verify`.

In an earlier 512-token run the fifth answer was cut short and the
last turn spent its entire budget without showing text. The benchmark
now rejects empty replies. The default for an explicit reasoning level
allows up to 1,536 tokens when the client omits the cap. On the final
turn the model used 945 reasoning tokens and 209 visible tokens.
Generating 48.19 tokens/s still meant waiting 20.53 s for visible text.
Keep the explicit client budget when comparing latency policies.

## Launch whole input blocks from the Chapel caller

CFabric supports more than one group of four inputs for batched
projections. Pass the true grid size and the block offset separately
for Q, K, V and the attention output. This keeps the same arithmetic
per row without repacking weights. In a rotating 24-layer projection
test at batch 16, four concurrent input blocks beat a single block
in 20 of 20 warm pairs (median GPU time 27.52 versus 31.72 ms).
A two-row, eight-input variant lost 19 of those pairs after winning
an earlier run. Retain four rows and four inputs per SIMD group.

With the previous grid, a five-trial stage trace at position 256 put
71.89% of sampled sixteen-row prefill time in the experts and 22.87%
in dense projections including bias. The median ordinary command took
176.53 ms with 175.84 ms on the GPU. Use the same context capacity as
the server for this trace. Smaller attention scratch buffers split wide
tiles into extra dispatches.

Run `build/profile-waits build/models/gpt-oss-20b.gguf --compare-grids`
to alternate one and four input blocks over the same 309-token prompt.
The full run won three of four warm pairs, with median wall time 3.691 s
versus 3.939 s and every logit unchanged. The two ranges overlap. These
are fresh prompts with warm weights and no prefix hits. Reuse beats
recomputing a shared prefix on follow-ups.

## Add bias and residuals in the projection store

CFabric `cf7a5b9e3` recognizes a named Chapel dot product followed by
FP32 additions from a read-only bias and a token-specific residual.
For aligned batched GPT-OSS projections, the lane that owns the output
adds the bias first and the residual second. This removes two dispatches
per layer, or 48 per batch. For each token, the separate passes used to
read and rewrite 5,120 QKV values and 2,880 output values in each of
24 layers. That is 1,536,000 logical bytes saved per token. Cache hits
and write combining affect actual DRAM traffic. Single-token projections
already included these additions.

On the M1 Max, run
`build/profile-waits build/models/gpt-oss-20b.gguf --compare-bias`
to alternate both schedules over a fresh 309-token lookup. Discard
trial zero. With concurrent input blocks and a 131,072-token context,
the fused path won three of four warm pairs. Median time through the
first prediction went from 4.329 to 4.225 seconds (2.4%). In an earlier
run with one input block grid and a 65,536-token context, fusion won
five of six pairs and medians fell from 4.375 to 4.055 seconds. Both
runs matched all 201,088 final logits. The timing ranges overlap.

Keep the separate bias passes for the native matrix comparison.
SIMD-group stores write entire fragments directly and bypass the lane
that adds the bias in the vector implementation. The vector tests match
the independent projections at widths 1, 2, 3, 4, 8 and 16.

## Keep input blocks close to their weights

CFabric `8e2df7eca` schedules neighboring input blocks on the same
16 weight rows in a batched Chapel Metal projection. Four SIMD groups
compute four rows each. Successive sets of four groups reuse those
weights for different input blocks. The inputs, weights and result
stay in their original order. This changes neither the per-lane dot
products nor the order of the FP32 reductions. Irregular row counts
and grids retain the original mapping. The schedule also applies to
the fused bias and residual kernels.

In a rotating 24-layer QKV and output projection test on M1 Max, the
16-row schedule beat the previous whole-grid order in all 20 warm
rounds. Median GPU time fell from 33.65 to 28.59 ms for 16 input tokens.
A four-row strip won only one round. The MLX tests covered widths with
a partial final block, row counts that need the fallback, and grids
that need multiple trips through the input loop.

The full-model comparison used CFLLM `3895942` and the fused Chapel
projections with four input blocks. We compiled both pipeline sets from
one source, disabling the strip branch in the control, and alternated
the two on one mapping. Each pass started from an empty prompt cache
and compared all 201,088 final logits on the same 309-token lookup.
After the cold pair the new order won four of four rounds. Warm
medians were 4.274 and 4.005 seconds (6.3% less), or 72.3 and 77.2
prompt tokens/s. Absolute times varied across sessions. Compare each
candidate against its own interleaved control.

## Recheck chat after changing the grid

The [same CSV](../pmai-coding-m1-max.csv) includes two more full-vocabulary
runs without tracing. Both used the same pmai client and four-second
pauses. The `cfllm-strip` run used the compiler schedule above and low
effort. All 12 reply hashes, prompt counts, cache counts and generated
token counts matched the earlier adaptive run. The separate `cfllm-off`
run used `--effort off` on CFLLM `e202cd6`, before strip scheduling and
bias fusion. It generated different text. Skipping reasoning can affect
quality and should be a client decision.

| Follow-ups 2 through 12 | Tokens | Request seconds | Output / wall s | Median first text, s |
| --- | ---: | ---: | ---: | ---: |
| CFLLM strip, low | 2662 | 70.10 | 37.97 | 0.924 |
| CFLLM direct, off | 641 | 19.53 | 32.82 | 0.328 |

The strip run took 73.05 seconds across all 12 turns, slower than the
earlier 68.55-second chat despite winning the paired prefill trials.
The follow-ups reused most of the prompt. Turn 12 reused 1,007 of
1,031 prompt tokens and took 0.358 s to finish prefill. Generating
945 reasoning tokens pushed first visible text to 20.32 s on the client.
Use the paired measurements for kernel decisions and the wall times
for the actual conversation. A faster prefill alone cannot remove that
reasoning delay.

## Match GPT-OSS chat formatting before comparing reasoning

Both pmai clients sent low effort to their respective servers. The native
server only put the effort line into the system message. For an explicit
reasoning level, use the GPT-OSS Harmony system header with the model
identity, cutoff, date, effort and valid channels. Format system instructions
as a developer message with the instructions heading. The first coding
prompt then had 193 tokens on both servers, up from 136 on CFLLM.

The [coding data](../pmai-coding-m1-max.csv) includes two more runs of
`tools/bench-pmai.py 18238 --suite coding --effort low` with full vocabulary,
tools disabled and four seconds between turns. The cap experiment kept
the old short header. The Harmony run had no separate reasoning cap.

| Follow-ups 2 through 12 | Output tokens | Reasoning | Request seconds | Median first event, s |
| --- | ---: | ---: | ---: | ---: |
| cfllm-strip | 2662 | 1808 | 70.10 | 0.924 |
| cfllm-cap128 | 1339 | 502 | 34.17 | 0.835 |
| cfllm-harmony | 912 | 136 | 25.71 | 0.775 |
| Ollama | 1003 | unreported | 48.01 | 0.706 |

With Harmony, turn 12 produced 16 reasoning tokens and first text at
0.946 s. All turns returned visible text. The 128-token cap stopped
analysis on three turns with the old header. These are individual chats.
The answers changed, and the measurements do not establish equal quality.
Ollama may stream reasoning before visible text. Compare request time
separately from decode throughput and keep effort, cap and template in
the experiment record.

## Keep automatic effort decisions out of the conversation cache

pmai's `--effort auto` uses an extra tool-free call with up to 32 output
tokens to choose effort. On native GPT-OSS the selector starts in the
final channel. Its instructions are different from the conversation.
One shared slot retained only one prompt token on alternating calls.
CFLLM `66d64f8` gives direct requests that fit in 1,024 positions
(including the output limit) a separate KV slot. pmai `189a15cb`
also maps automatic choices onto the three GPT-OSS levels before writing
guidance, so minimal and low use the same header and instructions.

A four-turn pmai smoke test used `--no-tools --provider cfllm --effort auto
--thinking-budget 64` with GPT-OSS 20B on a warmed M1 Max. Each turn ran
as a separate CLI invocation with one second between turns. The first
three requests asked for the numbers 7, 8 and 9 respectively. The fourth
asked why two threads incrementing a counter can lose updates. Both runs
gave the same four visible answers. Times include the selector and CLI.

| Turn | Selector choice | Before, s | After, s | Selector cache hit / input after | Answer cache hit / input after |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | minimal | 5.995 | 6.202 | 0 / 203 | 0 / 173 |
| 2 | low | 6.459 | 1.834 | 168 / 219 | 181 / 191 |
| 3 | medium | 6.674 | 3.752 | 176 / 219 | 40 / 198 |
| 4 | medium | 8.703 | 3.491 | 176 / 234 | 206 / 231 |

Turn 3 lost most of the answer prefix when effort changed. Similar
questions can receive different levels. The selector still has a cold
prefill and these measurements include concurrent Swift build activity.
Use fixed effort for kernel comparisons. To measure a separate three-turn
chat including decision overhead, use `tools/bench-pmai.py 9999 --provider
cfllm --effort auto --thinking-budget 64` and compare `turn_s`.

## Reuse effort across resumed chats

Repeated the four-turn smoke test above with the compact selector and
decision reuse in pmai. The first call took a 124-token selector prompt.
On turns 2 and 3 pmai reused low effort with no selector request. The two
answers reused 181/191 and 199/209 prompt positions. The debugging task
changed the local estimate and triggered a fresh decision in default mode.

| Mode | Selector calls | Turn 1, s | Turn 2, s | Turn 3, s | Turn 4, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--effort auto` | 2 | 4.215 | 0.642 | 0.884 | 4.385 |
| Also `--effort-model local` | 0 | 2.694 | 0.636 | 0.758 | 4.310 |

Both runs used `--thinking-budget 64`. The chat selector chose medium
on turn 4 and used 21 reasoning tokens. The local estimate chose high,
reached the 64-token limit and produced different text. These single
runs illustrate the cost of a cold decision and the benefit of a stable
prefix. They do not measure answer quality or System One latency.

## Vary the down projection tile independently

On the Apple M1 Max, a wider MXFP4 tile helped the single-token down
projection more consistently than gate/up. Moving from four to six rows
reduces the number of threadgroups per token from 720 to 480. Each group
still has four SIMD groups, one per expert, and one barrier. The lane now
holds six FP32 sums and the group shares 96 bytes of partials instead of
64. Actual register allocation and occupancy were not measured.

Run `make -s profile-experts` for repeated reads of the same 17,625,600
bytes and `build/profile-experts --stream` for 12 disjoint copies. Both
use generated data without opening a model. Each token visits the same
four experts in a different order with distinct hidden states. Small
binary fractions keep the scalar sums exact. Every output must match
`gpt_dot`, bias, ordered score mixing and residual addition bit for bit.
The CSV reports GPU time per dispatch and logical weight GB/s. Repeated
expert reads may hit cache, so physical bandwidth needs hardware counters.

Two runs per mode in repeated, streaming, streaming, repeated order.
Each run warmed every shape once, then rotated and reversed five variants
for 20 trials of 12 dispatches each. Times are median microseconds per
dispatch with quartiles in brackets. Wins compare the same trial.
A server held the model reservation throughout, so GPU load was uncontrolled.

| Weights | Tokens | Production 4 | Candidate 6 | Six-row wins |
|---|---:|---:|---:|---:|
| Repeated | 1 | 84.8 [84.5, 105.2] | 75.3 [74.9, 93.2] | 36/40 |
| Repeated | 2 | 196.7 [194.7, 234.1] | 179.3 [177.6, 212.9] | 29/40 |
| Repeated | 3 | 339.0 [286.3, 401.5] | 258.7 [214.5, 383.8] | 30/40 |
| Streaming | 1 | 85.6 [67.5, 86.3] | 76.5 [62.0, 76.9] | 37/40 |
| Streaming | 2 | 199.0 [185.9, 236.9] | 180.7 [178.9, 214.3] | 30/40 |
| Streaming | 3 | 301.0 [234.1, 435.4] | 311.1 [261.0, 415.2] | 22/40 |

For one streaming token the generic four-row control took 87.0 µs,
five rows took 81.0 µs and eight took 82.8 µs. Keep the candidate in
the profiler. The three-token median regressed and a full decode still
needs an isolated comparison with real routes, logits and token IDs.

## Fuse dequantization into the dot, and let the compiler use FMA

On a Ryzen 9 7950X3D the Flash CPU projections unpacked every packed
row into FP32 scratch (`gg_unpack`) and then dotted scalar-wise. The
binary contained no AVX instructions at all in those paths: CFabric
emitted only SSE for its Chapel and C kernels. Apparently because hosted
object output defaults to the baseline ISA unless `CF_X64_CPU` asks
for host features, and its VFMA node emitted separate multiply and
add even when AVX was enabled. CFabric `a6059a124` adds an `X64F_FMA`
feature bit (cpuid leaf 1 ECX.12, gated on AVX/OSXSAVE) and emits
single-rounding `vfmadd231` for packed and scalar multiply-add;
CFLLM's Makefile exports `CF_X64_CPU=native` on x86_64. That alone
moved Sophon-4B decode from 2.52 to 2.92 tok/s, which identified the
unpack, not the multiply, as the bound.

The fused kernels in `src/kernels/ggdot.c` (portable scalar) and
`src/kernels/ggavx.c` (host-compiled AVX2/FMA, cpuid-dispatched)
dequantize per group in registers and FMA against the activations,
one packed pass per row. CFLLM `ba43406` took decode to 11.9 tok/s.
Two accumulation details mattered: keep FP32 vector accumulators
across the whole row (one horizontal reduction per activation), and
share the dequantization over activation groups (four with AVX2,
eight with AVX-512, whose 32 registers fit the accumulators that
spill AVX2's 16). Oracle tests compare every supported type against
`gg_unpack` within 1e-6 relative; the first AVX2 Q8_0 attempt loaded
only 16 of 32 packed bytes per block and Q4_0 missed its −8 bias, both
caught by unit-vector checks against the unpack oracle.

Host-compiled objects also exposed a linker gap: GCC's
`__builtin_cpu_supports` reads libgcc's `__cpu_model` global, which
a CFabric-linked binary does not carry (`undefined symbol:
__cpu_model` at load), and foreign `.init_array` sections were copied
into the image but never called. CFabric `0f8dcb56e` synthesizes
`__cpu_model`/`__cpu_features2` at link time from a host cpuid probe
(native links only; `CF_NO_CPU_MODEL=1` or `CF_X64_CPU=baseline`
opts out) and harvests `.init_array` entries into the entry init
list. 40 of 42 probed features then match a GCC-linked binary
exactly; RDPID and AVX512VPOPCNTDQ stay clear on AMD parts where
libgcc enables them from its family table rather than CPUID bits.
False negatives are the safe direction for feature probes.

## Batch CPU prefill in chunks; profile before widening further

CPU prompt ingestion used single steps, re-reading every weight
matrix per token, because the tile path required GPU+GLM. The CPU
tile verifier already existed for speculative decode; wiring prefill
through it (with the head projection skipped, since tiles never cover
the final token) and then generalizing to a 256-token chunk engine
with per-projection activation grouping took Sophon-4B prefill from
2.92 to 53.5 tok/s on the 7950X3D (Ollama on the same file and CPU:
~400). Timer sections inside the chunk loop showed FFN projections
at ~70% of chunk time, running at the streaming kernel rate, with
norms, rotary and SiLU single-threaded at ~15% combined; those three
now split over the lane pool with identical per-element arithmetic.
F16C vectorized the FP16 cache expansion (read) and packing (write,
bit-identical to scalar `narrow()` on tested values). Full numbers
and reproduction commands are in [CPU performance](../flash.md#cpu-performance-sophon-4b-on-ryzen-9-7950x3d).

## Hot-cache microbenchmarks do not predict streaming kernels

Three locally-plausible optimizations won their microbenchmarks and
lost end-to-end on the 7950X3D, and were reverted:

- A VNNI integer dot (activations quantized to per-32 Q8 blocks,
  `vpdpbusd` lane-domain accumulation) measured 1.2× the FP kernel
  single-threaded and 1.5× threaded on an L3-resident matrix, but
  decode fell from 13.4 to 5.9 tok/s in situ. A reformulation with
  one accumulator per nibble group plus in-kernel prefetch reached
  only parity (70 vs 65 GMAC/s threaded) on a 377MB streaming
  matrix. Quantization overhead was excluded by measurement
  (~1ms/token); the kernel loses specifically when distinct weights
  stream from DRAM at 16 threads. Do not integrate integer dots on
  hot-cache evidence alone. A third formulation (int8: eight
  activations, weights expanded once, eight independent accumulator
  chains) reached only parity on the streaming bench as well
  (299 vs 314 GMAC/s threaded against the FP dot8 kernel), below
  the 1.3x integration gate that was set in advance. On this CPU
  the FP32 FMA path is the ceiling for Q4_K streaming dots.
- Hoisting the FP16 cache expansion into an FP32 scratch slice
  (unpack once per attend call instead of once per query head)
  regressed a 613-token prompt from 50.1 to 41.5 tok/s prefill: the
  scratch writes and re-reads cost more traffic than the redundant
  in-register unpacks saved. The FP16 cache is the right format.
- Pinning pool threads to physical cores (deduped via sysfs
  topology) followed a `taskset` median of 67.5 tok/s prefill that
  in-process pinning did not reproduce (pinned 48.4 vs unpinned
  55.0 medians in the same session). This machine swings ±10%
  between sessions; single-run and even median-of-3 comparisons
  across sessions are not evidence. Alternate within one session
  and distrust outliers above trend.

Update from the batched integer prefill work below: keeping Q4_K/Q6_K
weights packed and expanding one four-row panel per 256-column block in
L1 for all token tiles of a 16-token tile pair did clear the gate; the
earlier formulations either quantised per row or streamed expanded
weight bytes. The distinction is packed weight bytes kept at 4/6 bits,
not whether VNNI itself is fast.

AVX-512 dot1/dot4 for decode also measured parity with AVX2 on this
CPU (Zen 4 double-pumps 512-bit ops), so the AVX2 forms remain the
default there; AVX-512 pays only where register count matters
(dot8, and CFabric's 256-bit vector preference is unaffected).

## Widen vectors in the synth and the emitter together

CFabric's vectorizer hardcoded 128-bit widths in three places that
must agree: the synth type selection (`VEC_F32x4`, lanes=4), template
byte offsets (`u * 16`, `chunks * 16`, stride constants), and the
allocator's spill-slot width (2 units). Widening only one produces
silent wrong results rather than errors: offsets that assume 16-byte
vectors overrun into the next chunk, and a 256-bit value stored
through a 16-byte spill slot loses its upper half.

CFabric `7389ba0d7` adds `VEC_F32x8` end to end, gated to hosted
x86-64 builds that requested host features (`CF_X64_CPU` set, AVX
probed on the host, no GPU/Verilog compile), so other backends never
see the kind. Template offsets derive from `cf_vec_bytes(kind)`.
The packed-weights dot form stays at 128 bits because its widening
op produces `VEC_F32x4` values by construction; the template now
selects an effective kind/lane count instead of assuming the array
kind everywhere. Two encoding bugs were caught by testing against
baseline outputs: `vextractf128` puts the ymm source in the reg field
and the xmm destination in r/m (reversing them extracts the wrong
half), and its vvvv field must be 1111. With L=0 the instruction is
also #UD, which presented as SIGILL in the first widened CFLLM build.

Measured on Sophon-4B (7950X3D): prefill 51.4 -> 52.5 tok/s and
decode flat, because the hot projections are host-compiled kernels;
Chapel objects gained 242 ymm operands in qwen4.o. The widening
matters for Chapel-heavy CPU paths (Gemma4/Qwen4 norms and
reductions), not for the Flash projections.

## GEMM tiling does not beat the streaming dot8 kernel (prefill-gemm branch)

On the prefill-gemm worktree, two tile microkernels were benched
against the shipping AVX-512 FP dot8 on a 377MB streaming Q4_K matrix
(262144 distinct rows x 2560 cols, 64 activations, 16 threads):
a dequantized-FP32-tile GEMM (tile expanded once per 32x256 block,
reused for 64 tokens) reached 384 GMAC/s vs dot8's 449, and a VNNI
tile (weights expanded to INT8 tiles once per block, dpbusd against
per-token Q8 activations) reached 346 GMAC/s and was also numerically
wrong as written. The FP tile's losses are the scalar accumulator
array traffic (one horizontal reduction per row per token per column
block) replacing dot8's register accumulators across the whole row;
the dequantization it amortizes was not the bottleneck at 64-token
reuse. Neither clears the pre-set 1.5x integration gate, so the
branch keeps only the benchmark harness (`tools/bench-cpu-sophon.py`,
baseline prefill 50.1 tok/s on the 7950X3D) and the FP dot8 chunk path
remains the shipping implementation. Chunk widening past 256 was
also flat (1024 measured no gain), consistent with the kernel being
compute/latency bound rather than streaming bound at that point.

## Expanded INT8 repacking streams too many bytes (prefill-gemm R2)

The R2 prototype repacked Q4_K weights to INT8 tiles (expansion once
at load, dpbusd lane-domain kernel, 8 tokens × 8 rows) and measured
258 GMAC/s threaded-streaming vs FP dot8's 443-449 GMAC/s on the same
377MB of distinct weights. The expanded format streams 671MB per
pass instead of 377MB; at the ~32GB/s aggregate bandwidth both
kernels saturate, the int8 kernel's bytes-per-MAC disadvantage
(1 byte/weight/token-row vs 0.5) caps it near 260 GMAC/s no matter
how cheap the dpbusd is. A viable integer kernel must keep weights
packed at 4 bits in memory and expand in registers — which is the
cost the FP kernel already pays efficiently via widening converts.
The later packed-weight VNNI prefill path did exactly that: it streams
the original packed bytes once per four-row block, fills a tiny L1
panel, and reuses it across the 16-token tile pairs; that reached
~200 GMAC/s per core and 2.05-2.60x end-to-end prefill. Expanded INT8
repacking remains the wrong direction. See
[GEMM research](../gemm-research.md).

## Sharing activation loads across rows loses to register pressure

The last FP variant tried on the prefill-gemm branch processed two
weight rows per activation load (dot8x2: 8 tokens × 2 rows, and
dot4x2: 4 tokens × 2 rows), aiming to amortize activation loads the
way dot8 amortizes dequantization. Both were correct and both lost
badly on streaming weights: 210 and 266 GMAC/s vs dot8's 314-449
(threaded, same bench). The 8x2 form needs 32 zmm accumulators and
spills; the 4x2 form fits registers but still loses, because each
activation vector is loaded once and used twice while each weight
vector is loaded once and used 4-8 times in dot8 — the trade is
unfavorable and the reduced token parallelism per row hurts latency
hiding. With this, every measured formulation agrees: per-row
register-blocked FP dot8 over packed weights is the best kernel
found on this CPU, and the prefill gap to a GEMM-organized
implementation is structural, not a tuning delta.

## Widening is opt-in after the Gemma4 regression

The 256-bit widening above measured +2% prefill on Sophon-4B but
regressed Gemma4-31B CPU by ~18% wall time (55.6s → 67.9s for the
same 20 generated tokens, byte-identical output, taskset-pinned to
16 physical cores, verified on a rerun). Chapel-heavy kernels with
high register pressure spill their 256-bit values more, and Zen 4
double-pumps ymm ops, so wider is not automatically faster.
Widening is now gated behind `CF_X64_VEC8=1` in addition to a native
`CF_X64_CPU` build (CFabric `c1e311657`); FMA emission stays on for
native builds, which is where most of the measured gain was.
Treat per-model A/B medians, not instruction width, as evidence.

## Legacy CPU decoders need the fused dot too, not just Flash

Gemma4's CPU `rows()` still unpacked every weight row with scalar
`gg_unpack` and dotted with `cf_dot`, once per row per 32-token tile.
Swapping that loop to the fused `gg_dot`/`gg_dot4`/`gg_dot8` kernels
(g4run.c, CPU branch only) plus parallel RMS norm took Gemma4-31B
prompt+20 tokens from 55.2s to 14.4s on the 7950X3D with identical
output. The lesson generalizes: any remaining `gg_unpack`+`cf_dot`
projection loop is leaving roughly 4x on the table. Check other
CPU decoders (GPT-OSS CPU path, Qwen3 native) for the same pattern
before judging their prefill numbers.

## Register tile remainders must be vectorised, not sent to a scalar tail

The batched packed-weight projection (`gg_gemm` in `ggavx.c`) expands
each packed weight once for a whole tile of prompt positions and then
runs a register-blocked FMA loop. In a microbenchmark on a real
projection shape (2560x2560, 256 tokens) that measured 70.9 GMAC/s
against the shipped `gg_dot8`'s 28.4, and dequantisation became free:
the same kernel on already-expanded FP32 weights reached 55.2 GMAC/s,
so the expansion was no longer the cost.

Integrated, it was a **regression** on every model: Sophon-4B 0.82x,
Qwen3-Coder 0.90x. The cause was the ragged edge. Real projection row
counts are almost never multiples of the 12-row register tile (Sophon
q is 4096, k/v 1024, gate/up 9728 - remainders of 4 and 8), and the
remainder rows were sent to a scalar triple loop over rows, tokens and
reduction columns. Measured on the same shapes, that scalar tail cost
roughly 85x more per element than the vector path, so a third of the
rows dominated the projection.

Two things fixed it. The block is now decomposed into register tiles of
12, 8, 4, 2 and 1 rows, each a compile-time-constant microkernel, so any
row count is covered by vector code. The token tile is padded up to a
multiple of 32 in `gg_gemm_begin`, so there is no partial token block at
all. After that the same build measured Sophon-4B 1.27x, Qwen3-Coder
1.96x and Gemma4-31B 1.32x against the pre-change baseline, with greedy
output unchanged on every oracle.

The general lesson: a microbenchmark that only tests convenient sizes
will hide this. Gate kernels on the row counts and token counts the
decoders actually request, and treat a remainder path as part of the
kernel rather than as an edge case.

## A large accumulator that is read and written per microkernel call loses

Before the register-tile version, two "properly cache-blocked" GEMM
formulations were measured and both lost to the per-row kernels they
were meant to replace. They packed the activation panel and blocked the
reduction loop, which is textbook, but they accumulated into a full
[rows][tokens] buffer. For 9728 rows by 256 tokens that is 10 MB, far
outside L2, and it was read and written on every microkernel call. Both
measured 20-23 GMAC/s against the shipped kernel's 23.

Keeping the accumulator in registers across the whole reduction block,
and keeping the internal result in [rows][tokens] layout so every store
is contiguous (one transpose at the end produces the caller's layout),
is what made the same structure reach 70 GMAC/s. Register tiles must
also be compile-time constants: with a runtime `mr` or `nv` bound the
accumulator array is spilled to the stack and the kernel runs several
times slower. Measure the accumulator's cache footprint, not just the
weight traffic.

## Spreading experts over the lane pool is not free

Routed (MoE) prefill was grouped by expert so each expert is read once
per chunk instead of once per position. A second variant also spread
the experts themselves over the lane pool, so one dispatch covered a
whole layer instead of three dispatches per expert. It measured slower
than leaving the expert loop serial and letting each projection
parallelise over its own output rows: 38.6 against 40.2 tok/s on a
764-token Qwen3-Coder prompt on an idle machine, and considerably worse
under load. Per-lane gather and intermediate rows crowd the cache and
expert token counts are too uneven to balance. Update: that negative
used one shared projection workspace. Giving every lane its own
`GgScratch` and letting a lane run one complete expert removed the
shared-buffer contention and the per-expert lane barriers; with dynamic
expert claiming it cut Qwen3-Coder prefill from 96,530 to 3,745
dispatches and raised it from ~140 to 218 tok/s. The rule is to measure
the workspace and dispatch structure, not to reject expert parallelism
in general.

## A wrong test can look like a broken kernel

The first version of `tests/ggemm.c` compared the GEMM against a
reference that called `gg_pack_k` once per weight row. That function
encodes exactly one 256-value block, so most of every row was left
uninitialised malloc memory. The comparison then produced differences in
the thousands, and because the magnitude of the reference was garbage
too, a relative tolerance happily reported "ok". The symptom was that
results changed between builds (gcc -O2 against CFabric, and under
AddressSanitizer) even though the kernel was correct throughout. ASan
does not catch reads of uninitialised memory, and it cannot see a write
that stays inside the same allocation.

Write the reference first, make it obviously correct, and check the
magnitude of both sides before trusting a tolerance. `gg_pack_k`'s
contract is one block per call; the test now packs a row block by block
and its differences are 1e-5 to 3e-3 on every shape.


## Attention read the KV cache once per query head, not per KV head

The Flash CPU attention loop walked query heads. Each unpacked its KV
row from the FP16 cache, so a row was read and converted `heads/kv`
times: four times on Sophon-4B (32 heads, 8 KV heads) and eight on
Qwen3-Coder-30B (4 KV heads). On a 223-position chunk the attention
phase measured 4.29 s and the cache-traffic arithmetic matched it
exactly: 223 positions x ~655 visible x 4 KB per position x 4 x 36
layers = 86 GB at 20 GB/s.

Grouping by KV head (unpack a row once, score every query head sharing
it, keep each head's online-softmax order unchanged) cut attention to
0.90 s and prefill from 60.1 to 87.3 tok/s on Sophon; Qwen3-Coder went
44.2 to 59.3. The same `heads()` function serves decode, so decode rose
25.7 to 29.6 tok/s (1.15x) and 12.9 to 13.4 (1.04x). Chunk attention
also stopped dispatching per position; that had been 95% of Sophon's
prefill dispatches and is now two dispatches per layer.

## Measure the lane pool before calling its cost small

An empty 16-lane `q_parallel` dispatch measured 24 us (condvar
broadcast, 15 workers, `p->pending` update), against 1.2 us for a spin
barrier. On 32k dispatches per prompt that is a 0.8 s floor, and the
measured lock+wait share was 3.5 s of 12.8 s prefill and 0.38 s of 1.4 s
decode before attention batching. Batching the per-position attention
dispatches cut prefill dispatch count 32,329 to 6,085. A hybrid
spin-then-sleep pool is the obvious next step for the remaining wait,
which is still ~17-19% of prefill and ~20% of decode; it has not been
implemented yet.

## More lanes are not automatically faster

Raising the lane cap from 16 to 32 (32 hardware threads on this box)
gave +11% Sophon prefill but -8% Qwen3-Coder prefill and -10%/-16%
decode on the two models. SMT siblings share execution units and every
dispatch has to wake twice as many workers; decode calls the pool
hundreds of times per token. Keep 16 lanes.

## Q6_K was left out of the batched projection

`gg_gemm` only handled Q4_K, but all 36 `ffn_down` matrices in Sophon
Q4_K_M are Q6_K, as is `output.weight` in Qwen3-Coder: a third of
Sophon's weight bytes was still on the per-row dot8 path. Adding a
`gg_dequant_q6k_block` mirroring `q6_block()` and wiring it into the
GEMM gave 1.06x prefill on Sophon and 1.02x on Qwen3-Coder. Check
per-tensor quantisation types before assuming a GEMM covers the model.


## A fast kernel wrapped in per-call setup loses its speed

The batched packed-weight GEMM measured 71 GMAC/s on one core in
isolation, yet inside the decoder it delivered only ~20 GMAC/s per
thread. The kernel was fine; the wrapper around it was not. Every
projection call did `malloc`/`free` of the transposed activation and
output buffers (up to 10 MB each, so mmap and page-fault churn of ~2 GB
per chunk), `memset` of the output buffer, serial input transpose and
output scatter on the caller thread, and had every lane copy the
activation panel into a private scratch even though the transposed
activation is already laid out exactly as the microkernel reads it -
about 10 GB of redundant copy traffic per 256-token chunk.

Persistent per-session workspace, direct reads, store on the first
column block instead of clearing, and tiled parallel transposes with
contiguous-write loop order took Sophon-4B prefill from 88.5 to 159.5
tok/s and decode from 13.0 to 15.3. Always profile end to end: a kernel
microbenchmark that reuses its scratch hides all of this.

## Static work splits leave lanes waiting; claim work dynamically

With a fixed row split across 16 lanes, pool wait was 1.5 s of 6.5 s in
prefill: whichever lane was preempted or shared a core became the
critical path every dispatch. Claiming 12-row blocks from an atomic
counter (one block owns all its columns, so accumulators stay
exclusive and bit-identical) cut wait from 0.75 to 0.35 s before the
barrier change, and combined with the barrier below to 0.03 s. Also,
running the decoder under `taskset -c 0-15` was 12% faster than on all
32 hardware threads: when two of our threads land on sibling threads,
the slow one sets the dispatch latency for everyone.

## A condvar dispatch costs 24 us; spin first and publish lock-free

The lane pool woke 15 workers with a condvar broadcast on every
dispatch: an empty dispatch measured 24 us against 1.2 us for a pure
spin barrier. On a 768-token prompt that was 7,597 dispatches, and
~166 per decode token. Workers now spin for a bounded time for the next
generation, announce themselves in a `sleepers` counter with
sequentially-consistent atomics and recheck the generation before
blocking; the publisher stores the new generation and only takes the
mutex (to broadcast) when `sleepers` is nonzero. In a compute burst no
mutex is touched at all. Pool wait fell from 0.75 s to 0.03 s of
prefill, and decode gained 16-18% on both models. The lost-wakeup
argument is the subtle part: the worker increments `sleepers` and
rechecks under the same mutex the sleeper path releases, and the
publisher's seq_cst store/load pair pairs with the worker's seq_cst
add/load, so either the publisher sees the sleeper or the worker sees
the new generation.

## Strided writes in the output transpose

The transposed output scatter wrote `Y[t*rows + r]` for fixed r and
increasing t - stride `rows`, up to 39 KB - one float per cache line per
write. Looping over tokens outside and rows inside writes contiguous
64-byte runs (32 rows per tile) and reads the transposed buffer along
its contiguous axis. Scatter time dropped from 0.16 to 0.07 s per
256-token chunk. Input pack used the same loop order change. When
transposing, make the innermost loop write contiguous memory.

## Host object alignment and tail jumps in the static linker

CFabric's x86-64 object linker merged `.rodata` sections with their
internal 64-byte alignment but placed the whole constant segment only
at 16-byte alignment. GCC emits aligned `vmovdqa32`/`vmovdqa64` constant
loads for AVX-512 intrinsics; a 64-byte-aligned constant pool (the
gather index vector in the activation quantiser) ended up 32 mod 64 in
the linked binary and segfaulted, even though the `.o` had correct
alignment. Track the maximum input code/RO alignment and use it for the
output text and constant offsets.

Separately, the linker treated every `R_X86_64_PLT32` as a direct
`call` (opcode E8). GCC also emits tail calls as `jmp` (opcode E9) to
`memset`/`expf`; those were treated as raw PC-relative references to an
unresolved import, and the linker exited 1 with no diagnostic at all.
Handle both opcodes; both are five-byte rel32 instructions. A minimal
link of `main()` plus the offending host `.o` reproduced the silent
failure, and `readelf -r` showing a `PLT32` whose preceding byte was
`e9` located the case.

## The VNNI GEMM only paid off after matching operand signs

A per-row VNNI dot kernel had already lost when streaming weights from
DRAM. The batched packed-weight GEMM succeeded because it expands each
weight once for paired 16-token tiles and uses `vpdpbusd`'s full width.
A misleading microbenchmark kept eight accumulators but only reduced
two into the sink, so dead-code elimination halved the instructions and
reported ~605 GMAC/s; a correct multi-accumulator measurement gives
302 GMAC/s single-core against 75 GMAC/s for FP32 FMA. The kernel
reaches ~200 GMAC/s, roughly two thirds of the integer roof.

`vpdpbusd` multiplies unsigned bytes by signed bytes. Q4_K naturally
has unsigned nibbles and signed activations, so `_mm512_dpbusd_epi32`
must receive the broadcast weight as the first (unsigned) operand and
the activation as the second. Q6_K weights are signed (6-bit minus 32),
so flipping the operand order with a +128 activation bias makes the
accumulator `sum(w_s * (q + 128)) = sum(w_s * q) + 128*sum(w_s)`. The
constant term is one scalar correction per row and block:
`sum_g(sc_g * sum_w_s_g)`, because the per-group block scales multiply
it. It removes the per-group `macc` accumulator entirely; Q6_K rose
from 175 to 205 GMAC/s. Q4_K's min term still needs a second integer
accumulator.

The first clean kernel reached only 161 GMAC/s because `R=a` was a
runtime loop bound on a four-row tile; the compiler emitted masked tail
branches inside the hot loop. Padding the last block to a compile-time
four-row tile (zero weights and scales for absent rows, discard the
extra stores) raised it to ~190 GMAC/s. Splitting the eight-step chain
into two accumulators changed nothing (115 -> 115 GMAC/s before the
loop cleanup), so dependency latency was not the limit. Expanding
weights into pre-broadcast 64-byte vectors dropped throughput from 187
to 160 GMAC/s because the extra stores and loads ate the gain, and an
inline-asm folded memory-broadcast `vpdpbusd {1to16}` performed the
same as the compiler's separate broadcast (~204-205 GMAC/s). Test both
signs and count real vector instructions before assuming the roof.

## Attention vector loops must not call expf inside the head loop

The grouped attention loop did one dot product and one rescale per
query head per KV token, calling external dot and update helpers each
time. Moving the whole head group into one AVX2/F16C helper and
splitting it into three phases (all vector dots, all scalar `expf` calls,
then pure vector updates) cut isolated single-thread kernel time 24%
and removed the repeated AVX2-availability checks. Only one `expf` is
needed per score: when the score does not exceed the running peak,
`old` is exactly 1 and the update is one FMA; when it does, `weight` is
1 and the rescale is one FMA. The branch changed no greedy output.

For Gemma4's FP32 cache, keep a 64-float (`eight ymm`) block of the
output `y` in registers while streaming the KV scan (blocking the width
axis, not just reusing the loaded value), so `y` is loaded and stored
once per block instead of once per KV row. Attention measured 4.2 s to
2.7 s in a 839-token Gemma forward pass. Handle the circular local-cache
offset in every block loop and keep the two-pass peak/softmax order;
numerically equivalent vector accumulation order is part of the
correctness gate (byte-identical greedy output on five prompts).

## CPU prefill was silently missing its first 32 tokens

`fsession.c` gated prefill-chunk scheduling on `fg_schedule()`, which
is a CUDA graph kernel switch at >32 visible tokens. On CPU it rejected
every chunk whose start and end crossed the 32-token boundary, so the
first 32 prompt tokens went through the old four-token path while later
tokens used 256-token chunks. Applying the schedule check only on GPU
removed a ~1 s stall on Qwen3-Coder and a smaller one on Sophon-4B. Any
GPU scheduling check applied on the shared path must include the device
predicate.

## Routed experts parallel across lanes when each has its own workspace

A previous attempt to spread experts over the lane pool lost because
the workers contended on one shared projection workspace and each
expert was split around the pool's barriers. Giving each of the 16
lanes a private `GgScratch` and letting a lane run one complete expert
(gather, serial gate/up/down, SiLU, accumulate later by token) drops
Qwen3-Coder's prefill dispatch count from 96,530 to 3,745
(`CF_POOL_STATS=1`) and raises prefill from ~140 to 218 tok/s. The
weighted sum runs as a separate per-token parallel pass with the sorted
`rpos[t*count+k]` map so contributions accumulate in original top-k
order without cross-lane races. This needs a routed workspace holding
`nmax*top_k` token rows (~44 MiB for Qwen3-Coder at 256 positions).
Also do not send small expert batches (<32 tokens) back to the scalar
per-row path just to cut dispatches: that measured 115 vs 140 tok/s
before the expert-parallel change, because the batched GEMM still wins
from eight tokens upward. Re-measure an old negative when its resource
or dispatch structure changes.

## Larger Gemma4 CPU tiles need dynamic workspace

Gemma4's CPU prefill was capped at 32 tokens by fixed `State` arrays,
so a prompt streamed every 31B weight matrix once per 32 tokens. Moving
the per-position q/a/gate/up/h/local/global buffers to heap storage sized
by a device-specific tile cap and using 1024 positions on CPU cut the
number of complete weight passes for a 755-token prompt from 24 to one,
with its attention kernel optimized separately. Tile sizes 256, 512 and
1024 measured 34.7, 37.5 and 39.3 tok/s respectively in the same
pre-attention-optimization session; 1024 was kept because the benchmark
prompt fits in one batch. The larger CPU workspace costs about 340 MiB
for the 31B model and is limited to CPU so GPU/Metal tile geometry stays
unchanged. `reuse` alignment in prefill also uses the device tile cap,
not the GPU constant.
