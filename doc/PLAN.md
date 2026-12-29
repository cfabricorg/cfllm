# CFLLM implementation plan

CFLLM already runs, serves, forwards, pulls, benchmarks and trains through
one executable. For runnable commands see [getting started](getting-started.md),
[serving](serving.md) and [tests](testing.md). The [source map and results](decisions.md)
connect current behavior to code, measurements and known costs.

This plan sets **acceptance criteria for future work**. A feature can
work today without meeting every [release gate](#how-to-earn-a-performance-claim).
The main performance test is a coding session on Jetson AGX Thor, including
the first visible token after a late edit to a long prompt.

## What “only CFabric” means

**Today** the [package](../cfpkg.toml) uses [Make](../Makefile) to order
the C and Chapel build. The NVIDIA driver compiles embedded PTX.
`make hip` uses hipcc and `make metal` uses Xcode. Python runs the optional
[catalog router](serving.md#discover-or-supervise-providers), some tests,
external engines and hardware experiments.

**Proposed strict build** — pin a matching CFabric and runtime by digest.
Compile and link every project source, including generators, tests and
benchmarks, with CFabric. Allow OS libraries, networking libraries and
drivers via C interfaces. Record dependencies, trace child processes and
reject silent compiler delegation. Prove the CPU and gateway builds first.

A strict GPU path would need directly loadable binaries and proof that
the vendor does not recompile them. Compilation via the
[CUDA driver](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html),
[HIPRTC](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html)
or [Metal](https://developer.apple.com/documentation/metal/mtldevice/makelibrary%28source%3Aoptions%3A%29)
would require explicit opt-in even if the artifacts are cached. Hide
ineligible backends in strict mode and explain an explicit selection
failure. Never forward a local prompt as an implicit fallback.

## Language choices

| Intended owner | Responsibility | Evidence needed |
|---|---|---|
| [C service](server.md) | CLI, HTTP, routing, deadlines, downloads and jobs | Cancel a stream under load across two pools. |
| [C loaders](safety.md) | Tokenization, templates, files and checked views | Validate shard metadata before publishing views. |
| [C99 runtime](runtime.md) | ABI, transport, queues, KV pages and device events | Retain submitted buffers until the final reader completes, even after cancellation. |
| [Chapel](chapel.md) | Model operations, sampling, training and specialized kernels | Match a C reference through a decoder block and its cache updates. Inspect instructions and memory traffic. |
| [CFabric](cfabric.md) | Frontends, shared optimizations and target support | Trace mixed links and verify generated code on each target. |

### Chapel pilot and remaining gaps

Start from the [current evidence](chapel.md#current-evidence),
[Qwen4 row kernels](../src/kernels/qwen4.chpl) and
[TinyStories decoder](../src/models/stories.chpl). Replace raw pointer
contracts with checked borrowed views and keep one worker budget.

- Verify slices, promotion, task captures, joins, reduction intents and
  [SIMD tails](cfabric.md#shared-vector-lowering) against scalar results.
- Test packed scales, accumulator precision and fusion on an odd final
  group without expanding dense weights.
- Compare a sharded projection to a single-device reference. Inject a
  failed peer transfer and verify ordering and recovery. Remote HTTP
  providers handle whole requests outside the Chapel locale model.

### What model authors should write

Express `linear` and `attention` as [named Chapel operations](chapel.md#model-notation).
Keep [tiling and placement](chapel.md#target-dependent-parallelism) separate
so CPU and GPU schedules can change under one [numerical contract](safety.md#numerical-contracts).
The [earlier Fab sketches](cfab/README.md#earlier-model-and-projection-sketches)
illustrate the same problem.

### Concurrency and failure handling

| Scope | Owner and synchronization | Failure rule |
|---|---|---|
| Request | One supervisor owns the deadline, stream and child tasks. Child handles must be joined or moved to another scope. | Cancellation stops admission and signals children. Only the supervisor can publish a terminal event. |
| Queue | Bounded channels carry IDs, generation numbers and owned descriptors. Reserve capacity for cancellation and completion. | A full queue applies backpressure. Never block a worker waiting for space in a queue only it can drain. |
| Batch | One worker mutates slot state and page tables. Readers share immutable pages. | Discard stale generations. A cancelled slot remains reserved until readers finish. |
| CPU | One persistent pool per configured CPU budget. Workers consume disjoint tiles and combine partial reductions at a join. | Nested parallel work shares the pool or runs inline. No per-token thread creation. |
| GPU | Submission moves a buffer lease into an event. Completion returns it to its owner. | Client disconnect cannot free in-flight storage. Quarantine outstanding leases on device failure until teardown establishes safety. |

Enforce [access and completion rules](runtime.md#ownership-and-completion)
at the ABI and check them statically where possible. Use generation checks
for dynamic page IDs. See [negative cases](safety.md#acceptance-tests)
and [earlier compiler probes](cfabric.md#earlier-compiler-probes) for limits.

Start with mutexes and condition variables. Protect and recheck predicates
under the same lock. Wake both ends on close. Hold no locks over I/O,
callbacks or device waits. Before introducing atomics, measure contention,
document publication and reuse ordering, and test ARM64 and x64.
Keep a serial executor for replay and test [shutdown](server.md#cancellation-and-shutdown).

### Acceptance tests for the language work

1. Write one projection and one decoder block with a C oracle. Run single-thread, pooled and device schedules against identical inputs. Include odd dimensions, empty batches, aliasing and repeated page IDs. Verify rejection of invalid programs as well as numerical output.
2. Run the C pool with queues of capacity one, slow consumers, producer failure and cancellation at every handoff. Compare exact ID sets with a serial run. A count and checksum can miss duplicate work. Require bounded shutdown, no lost wakeups, no residual handles and stable memory across repeated cycles.
3. Inject late and out-of-order completions, queue closure and device failure. Require one terminal event per request, zero premature page reuse and matching lease counts after drain. Replay recorded schedules with one worker and stress with many.
4. Compare generated code, allocations, thread creation, queue wait, actual worker utilization and p99 latency. Promote a language abstraction only when it preserves the tuned kernel choice and meets the same end-to-end gates. Keep failed cases as compiler regression tests.

### Numeric code generation on Thor

The table below is a historical baseline. Later [Fab and C measurements](cfab/bench/README.md) include vectorized row updates and contiguous parallel chunks. Re-run these comparisons as the Chapel subset grows.

Linux ARM64, Jetson AGX Thor, CFabric 1.6.0, local tree based on `1469a7af` with uncommitted changes. Two local builds were observed during testing, SHA-256 prefixes `9aed263879ee` and `9acf089ec12c`. Both produced byte-identical dot-product objects for each language. Use the second build as the reference for the table.

| Mechanism | Layer | Scratch files | Source lines | Fixtures covered | Evidence |
|---|---|---|---:|---|---|
| C99 counted loop | CPU and device | `kernel.c` | 5 | 8/8 CPU, 3/3 GPU emitters | Measured 24.9 µs per longest row, NEON `fmla` |
| Fab range loop | CPU and device | `kernel.fab` | 5 | 8/8 CPU, 3/3 GPU emitters | Measured 108.9 µs, scalar `fmadd`. A typed while loop and wider count also stayed scalar. |
| CFabric Rust raw-pointer loop | CPU and device | `kernel.rs` | 8 | 8/8 CPU with runtime, 0/3 GPU emitters | Measured 109.5 µs. Needed panic symbols from `libcfabric` and the hosted link path. Device emission rejected `setjmp`. |
| Fab truth table | Build tool | `effort.fab` | 16 | 15/15 combinations | Matched C and the cached encoder's table using CFabric's built-in runner with an empty tool search path. |
| C warp reduction | NVIDIA | `greedy.c` | 16 | 4/4 batch sizes on Thor | Matched CPU indices. For 64 rows, 8.0 µs per queued launch including host submission, range 4.1–8.4 µs. |

The CPU test used two FP32 arrays offset by one float. For indices `i = 1..n` inclusive, set `a[i] = i % 21 - 10` and `b[i] = i % 7 - 3`. The exact sum of products at length 131,073 is 524,261. Times are medians of seven runs of 1,024 calls on CPU 6 at that length using process CPU time. The CUDA test used seven groups of 1,024 launches with resident buffers and one stream synchronization per group. These warm microbenchmarks ran with variable clocks. They establish a vectorization opportunity and a working port, with no comparison against a production engine. Turn the CPU and policy cases into milestone 0 tests. Keep the CUDA check separate and the Fab and Rust comparisons optional.

| Fixture | Layout | Count | Size or shape | Existing reference |
|---|---|---:|---|---|
| Dot product | Empty, tails, full vectors, long row | 8 | 0, 1, 31, 32, 61, 2,048, 4,097, 131,073 elements | CFabric `tests/programs/15_simd_autovec.c` plus the new exact cases |
| Qwen4 effort | Thinking unset, false or true crossed with effort unset, off, low, high or xhigh | 15 | 11 valid, 4 conflicts | Cached `encoding_qwen4.py` and Thor `check_answers.py` |
| Greedy finish | 61 partial maxima per row | 4 | 1, 3, 8, 64 rows | Thor `kernels/qwen4/tuning/bench_greedy.py` |
| Captured PTX | Triton, CuTe, FlashInfer | 248 + 12 + 2 | Smallest files 5,058 / 5,206 / 6,810,390 bytes | Thor `kernels/qwen4/index.json` and PTX scan |

See the [build and linker findings](cfabric.md#earlier-compiler-probes) for host and cross-target coverage.

## Proposed source tree

Follow the [current source map](decisions.md#where-to-change-code) when
editing this checkout. The intended boundaries are a small public C API,
service and loaders, model and training code, device backends, reference
kernels, specialized kernels and independent tests.

Use one header per interface, opaque handles and explicit lifetimes.
Pass fixed-width IDs, sizes, strides and borrowed spans. Check 64-bit byte
arithmetic and alignment. Document legal in-place operations and apply
`restrict` only for disjoint buffers. Isolate backend selection in discovery
and registration.

## Serving and routing

[Local servers and forwarders](serving.md) already have different
[endpoint coverage](api.md). Native Qwen4 chat defaults to
[reasoning off](qwen4.md#start-the-server). The following are design goals
for extending [the server](server.md).

1. Publish field-level compatibility for [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/),
   legacy completions and the text and tools subset of Responses. Preserve
   request IDs, usage, stop reasons, tool deltas and endpoint-specific
   stream events. Reject unsupported fields explicitly.
2. Keep messages structured until routing. Declare each pool's aliases,
   revision, adapter, context, effort mapping, concurrency, timeout,
   credentials and health probe. Restrict remote execution to configured
   pools. Enforce local-only requests under overload.
3. Distinguish omitted effort from explicit `none`. Normalize Chat's
   `reasoning_effort` and Responses' [`reasoning.effort`](https://developers.openai.com/api/docs/guides/reasoning).
   The earlier Thor launcher mapping used `high` by default, `none` as
   `off` and preserved `low`, `high` and `xhigh`. Check conflicts with
   `chat_template_kwargs`. Route unsupported levels to a capable provider
   or return 400. Never approximate reasoning effort by truncating output.
4. Filter by policy, capabilities and capacity before predicting finish
   time. Combine queue delay, round trip, uncached prefill and expected
   decode time using rates by model, device and length. Bound queues,
   enforce fairness and deadlines, and return retry guidance.
5. Pin each stream. Retry only after an explicit decline or connection
   failure before submission. Never splice generations. Propagate
   disconnects, cap slow readers and isolate repeatedly failing providers.

For [incremental I/O](runtime.md#network-io), evaluate epoll on Linux and
kqueue on macOS. Keep loopback as the default. Plan API keys and a TLS
termination point, verify [outbound certificates and hostnames](https://curl.se/libcurl/c/CURLOPT_SSL_VERIFYPEER.html)
and keep credentials and prompts out of logs.

## From a model ID to a token

**Available now** — list shortcuts with `./cfllm pull --list`, or supply
both a repository and a filename with `./cfllm pull OWNER/REPO[@REV] FILE`.
See [GGUF downloads](getting-started.md#pull-a-gguf-or-use-a-local-file)
and [supported layouts](getting-started.md#model-files). Qwen4 uses
[existing snapshots](qwen4.md#check-the-model-files).

The general loader and scheduler still need the following checks.

- **Acquire snapshots.** Resolve revisions via the [Hub API](https://huggingface.co/docs/hub/en/api).
  Reuse [cached snapshots and blobs](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache)
  read-only. For gated or sharded models, bound parallel work, check the
  revision on resume and verify sizes and digests before atomic publication.
  Test offline restart. Strip credentials on cross-origin redirects.
  Never execute repository code.
- **Validate inputs.** Check single and sharded [SafeTensors](https://github.com/safetensors/safetensors#format)
  for duplicate names, missing shards, bad ranges, overlaps, shapes and
  unsupported formats before device allocation. Key packed copies by
  source digest, layout version, precision and target. Freeze token IDs
  for Unicode, templates, special tokens, stops and streaming.
- **Prove the decoder.** Compare a tiny fixture and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main)
  layer by layer, from embedding through RMSNorm, biased QKV, rotary
  positions, grouped-query attention, residuals, SwiGLU and final logits.
  Compare cached decode with full recomputation. Start with greedy FP32.
  Budget error separately for seeded sampling, BF16/FP16 and packed INT8/INT4.
- **Plan and schedule.** Resolve tensor IDs, scratch lifetimes and kernels
  at load or warmup. Keep hot batch state contiguous. Avoid file I/O, JIT,
  allocation, string lookup and device-wide waits during decode. Budget
  prefill chunks alongside decode. Reserve weights, scratch, KV, recurrent
  and draft state plus headroom before admission.
- **Preserve isolation.** Share immutable pages with copy-on-write tails.
  Key reuse by isolation domain, model and adapter revisions, token prefix,
  positions, execution settings and layout. Pair KV with convolution and
  recurrent checkpoints. Release only after the last device event.
- **Place computation.** Prefer whole-model placement and resident state.
  Partition CPU work by output tiles. For larger models, measure transfers
  across contiguous layer groups and overlap copies. Measure interconnect
  and collectives before adding tensor parallelism.

## Hardware and kernel roadmap

| Target | First implementation | Qualification |
|---|---|---|
| Linux ARM64 and macOS Apple Silicon | Scalar C, then NEON, packed GEMV for decode and tiled GEMM for prefill | Run tail, alignment and mixed-precision tests on Thor and an Apple CPU. Gate dot-product, BF16 and wider extensions on detection and correct code generation. |
| Linux and macOS x86-64 | Portable C and SSE2 baseline, then feature-dispatched AVX2/FMA and wider paths | Run binaries on real x64 hosts and check fallback on a machine without optional instructions. |
| NVIDIA on Linux ARM64 and x64 | CFabric PTX, resident arguments, streams and `cf_cuda_launch_device` | Start on Thor and repeat on a discrete GPU. Verify nonuniform MMA fragments, packed weights, graph replay and driver compatibility. |
| AMD on Linux x64 | HIP backend, resident buffers, batched submission and wave-specific reductions | Validate on an actual Radeon or Instinct device. Benchmark transfers, wave size and matrix operations independently. |
| Apple GPU on macOS ARM64 | Metal backend, shared memory where appropriate, batched command buffers | Validate on Apple Silicon. Measure synchronization, memory pressure and SIMD-group tiling. |

Use the [Chapel kernel roadmap](chapel.md#specialized-kernels) to implement these targets. Select kernels by operator, architecture features, dtype, packing, shape bucket, stride and alignment. Keep the portable path for unsupported shapes. Separate bandwidth-limited decode from compute-heavy prefill. Profile bytes per token, achieved bandwidth, queue gaps and launch count before changing a kernel. Tune offline and persist winners by device, driver and compiler version.

### Replacing the Thor stack

This is the original migration checklist. For work since that inventory,
see [Qwen4 profiles](qwen4.md) and [measured progress on Thor](qwen4-thor.md).

In the original inventory, `../../vllmthor` was absent relative to the CFLLM root. The provisional reference was `../../vllmqwen` at `f289bb3`. Its scripts, checks and traces are migration inputs only. Confirm the intended deployment and record a profile manifest before cutover. The FP8/MTP kernel capture and the NVFP4/DFlash2 serving profile use different weights and execution paths.

1. Inventory each launcher, model ID, API alias, context limit, template, tokenizer, tool parser, quantization and draft. Keep unsupported profiles behind the gateway. Start with the full `run-qwen4-good.sh --original` text profile. Track the default Qwen3.8 launcher and other models separately. Require explicit coverage for vision and other modalities before retiring their routes.
2. Use `kernels/qwen4/index.json` for provenance, source, warp counts and scratch requirements. All 262 captured PTX modules target `sm_110a`. None exports a `cf_k_N` entry. Of these modules, 184 reference Y or Z indexing registers and 103 of 248 Triton variants declare more than 16 KiB shared memory. CFabric's current launcher uses two device pointers and a one-dimensional grid. Capture the original outputs, implement a scalar C reference and port each algorithm to Chapel as device support becomes available.
3. Record licensing, revision, input layouts, reference outputs and timings before each port. First reproduce the one-warp `overrides/greedy` reduction including earliest ties, signed zero, infinities, subnormals and upstream NaN handling. Then rank hot operators using a live trace. Prioritize fused normalization and packing, small projections, routed experts, paged sparse attention and recurrent updates by time saved per request.
4. Exercise the cached `RadixArk/Qwen4-35B-A3B-NVFP4` snapshot `7d83fac3c8f0` as a loader test. Its index contains 124,267 entries across 11 shards. Implement its native `tiktoken.model` encoding, chat and tool rules, hyperconnections, per-layer embeddings, 30 linear and 10 full-attention layers, and 8-of-256 expert routing. A generic dense decoder cannot run this checkpoint.
5. Validate the target alone. Add the cached DFlash2 draft `cb9d9b218715` with its target hidden-state taps, then verify every proposal against the target. Restore KV and recurrent state on rejection. Measure accepted tokens per step and verification cost. Keep shortlist experiments on the draft. Changing the target vocabulary or expert count requires a separate quality report.

At 524,288 tokens, dense FP8 KV for the ten full-attention layers alone would cost **5 GiB per sequence** (10 layers × 2 for K and V × 2 KV heads × 256 values × 1 byte × 524,288). Budget sparse indices, recurrent checkpoints, draft state, scales and fragmentation separately. Test one full window and four concurrent sessions independently before claiming four full windows fit.

## Fine-tuning

The [training guide](tune.md) covers TinyStories, Qwen3 output adapters
and [Qwen3 query and value adapters](tune.md#tune-qwen3-query-and-value-projections).
Qwen3 training and inference share a tokenizer and non-thinking template.
With `QWEN3_DIR` set to the local checkpoint, [run the Qwen3 checks](testing.md#qwen3-8b)
for decoding, finite-difference gradients, loss and resume.

Extend deterministic resume coverage to optimizer, random state and
data position. Test overfitting a fixture and held-out loss. Qualify
[PEFT export](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)
with the base revision. Load, batch, unload and roll back two adapters
without sharing prefix state across them. Budget memory and reserve a
separate worker before offering full training or asynchronous jobs.

## How to earn a performance claim

Compare engines on identical hardware, model revision, quantization, tokenizer, context, effort, sampling, output policy, concurrency and power mode. Report differences explicitly. Compare against the fastest eligible release of the Thor stack, vLLM, SGLang, TensorRT-LLM, llama.cpp or MLX for each workload. Keep remote service latency and gateway overhead separate from local inference. Re-run baselines when publishing.

| Workload | Record |
|---|---|
| Short interactive and saturated serving, 1, 4, 8 and increasing clients | Time to first token, inter-token latency, request p50/p95/p99, per-client and aggregate tokens/s, completed requests/s within the latency budget |
| 8,192, 32,768 and 102,400 token prompts, cold, repeated and late edit | Prefill tokens/s, reusable tokens, checkpoint hits, first-token latency, peak host and device memory |
| Thor 96-request coding and answer suite | Total wall time, all 64 answer checks, output lengths, truncations, tool validity and executable code tests |
| Training, cold start and overload | Time to target loss, train tokens/s, peak memory, model load time, cancellations, queue limits and recovery |

Historical context from `kernels/qwen4/exuo/TRIALS.md` illustrates the risk of optimizing the wrong metric. The full model averaged **68.0 s** for 96 requests at **134.8 tok/s** short single-client decode. Four experts reached **149.0 tok/s** but took **129.5 s** and lost exact answers. Use the original prompts and remeasure locally. Preserve `tuning/THOR_LESSONS.md`'s late-edit workload as a first-class benchmark.

**Proposed release gate.** First pass tokenizer, logit, greedy, sampled-distribution and API tests with documented tolerances per precision. Require no lost deterministic answers, no new truncations, no memory-budget violation and no p95 latency regression over 5%. Alternate at least five independent warm launches per engine, separating cold runs. Publish raw results, clock and thermal readings, build digests and confidence intervals. Target at least 10% lower median wall time on the matched Thor suite with a 95% confidence interval excluding zero improvement. Declare wins only for measured combinations. Record losses and unsupported cases.

## Delivery order

These are qualification milestones. A working command alone does not
establish that a milestone has passed.

| Milestone | Available starting point | Remaining exit test |
|---|---|---|
| 0. Reproducible build | [CPU checks](testing.md) and [projection comparisons](cfab/bench/README.md#shared-vector-lowering-on-thor) | Pin the toolchain, trace compilers, verify ABI, pool and replay. Distinguish emitted, executed and timed targets. |
| 1. Gateway | [Forwarding profiles](serving.md#forward-requests) | Stream, cancel, handle overload and exercise effort mappings across two pools while enforcing local-only policy. |
| 2. First local model | [TinyStories](getting-started.md#generate-a-story), `pull`, `inspect`, `run` and `./cfllm PROFILE.toml` | Restart offline and match token IDs, per-layer values and greedy API output for each reference model. |
| 3. Local performance | [Chapel kernels](chapel.md) and [benchmarks](testing.md#benchmark-generation) | Qualify continuous batching and paged KV. Report cold and warm CPU and GPU runs with allocation and transfer budgets. |
| 4. Parallel workstreams | [Thor](qwen4-thor.md), [HIP](radeon.md), [Metal](gpt-oss.md) and [LoRA](tune.md) | Qualify each on real hardware. Validate long edits, device parity and adapter round trips. |
| 5. Cutover | [Thor inventory](#replacing-the-thor-stack) | Replay approved traffic, canary each alias, monitor it, drain old sessions and restore the old route on failure. Retire only after full compatibility checks. |

### Changes worth making in `../cfabric`

Follow the [compiler roadmap](cfabric.md) alongside these milestones. Start
with mixed linking, checked views and C resource lifetimes. Keep the model
formats, provider policies and tuning data in CFLLM.
