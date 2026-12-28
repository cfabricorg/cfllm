# CFLLM implementation plan

**Pilot Chapel in CFabric for numerical kernels and task coordination before expanding Fab concurrency.** Keep Fab for model notation and generators, V for the bounded service pilot, Typed Forth for ownership tests and C99 for the execution runtime and reference kernels. Compile every project source with CFabric. Keep one small C ABI for applications and a `cfllm` executable for serving, pulling, running, training and benchmarking. No Python, PyTorch, Triton, Cargo, CUDA C++ or separate shader toolchain in the product build.

The first useful release puts a stable OpenAI-compatible address in front of existing servers. Replace one model and device at a time behind that address. The first performance target is a real coding session on Jetson AGX Thor, including the first token after editing a long prompt.

**First implementation task.** Build a single command, `make check`, that runs the Fab effort generator, compiles a C consumer, checks all 15 policy cases and compares scalar and optimized dot products. Add the bounded V worker test and Typed Forth rejection cases. Trace the compiler processes. Add `make check-cuda` separately so CPU builds work without a driver. The [delivery order](#delivery-order) gives the next milestones.

This is a design and a set of acceptance tests. The measurements below are feasibility probes. There is no CFLLM inference throughput result yet.

## What “only CFabric” means

Pin a prebuilt CFabric and matching runtime by digest. Compile every project source, including generators, tests and benchmarks, with that binary. Use Make only to order commands. Permit installed OS libraries, networking libraries and hardware drivers through C interfaces. Record the dependencies and trace child processes in CI. A build that silently delegates compilation fails.

| Mode | How it works | Availability |
|---|---|---|
| Strict, the default | CFabric emits native host code and links it internally. No other compiler runs at build or execution time inside CFLLM. | Start with CPU inference, training and the remote gateway. The remote service's implementation is outside the build. |
| GPU with vendor compilation, explicit opt-in | CFabric emits PTX, HIP C or Metal Shading Language. The [CUDA driver](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html), [HIPRTC](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html) or [Metal](https://developer.apple.com/documentation/metal/mtldevice/makelibrary%28source%3Aoptions%3A%29) compiles it on the machine. | Useful for porting and benchmarking today. These paths **do use another compiler**, even in process. Label results accordingly. |

Strict GPU support requires CFabric to produce directly loadable device binaries and a verified load path without vendor recompilation. Track feasibility separately per vendor, especially Apple. Caching a vendor-compiled artifact does not meet that requirement. In strict mode omit ineligible backends from discovery and explain why an explicit request failed. Never send a local prompt elsewhere as an implicit fallback.

## Language choices

**Give the application two ways to express parallelism.** A request has a lifetime, a deadline and a stream of results. An operator has shapes, data dependencies and independent tiles. A request can be cancelled while its GPU work is still in flight. The language must make both lifetimes visible. Using the fastest dot-product frontend for every task would miss this distinction.

| Responsibility | First implementation | Long-term choice and reason |
|---|---|---|
| Model architecture, forward and backward passes | Fab generators and named C operators | Compare Chapel arrays and reductions with Fab indexed expressions using the same shape and effect checks. Keep a decoder block readable as equations. |
| Model profiles, effort rules, kernel eligibility | Fab | Generate deterministic data with `cfabric tools/profiles.fab`. Keep user configuration as data. |
| Endpoint health, download queues, routing, training job supervision | V pilot | Typed channels and joined workers already work in CFabric. Start with one bounded download pool. Promote V to serving only after lifetime, shutdown and mixed-link tests. |
| HTTP, SSE, TLS integration, file mapping, CLI and public API | C99 | Use an incremental I/O loop, installed [libcurl multi](https://curl.se/libcurl/c/libcurl-multi.html) for outbound HTTPS and a stable C ABI. Send complete request descriptors to the router. |
| Tokenizer, chat rendering and weight loading | C99 byte spans and Fab-generated rules | Keep large inputs in place. Validate lengths and offsets before creating typed views. |
| Batch formation, KV storage, memory planning, device queues | C99 runtime | Each device worker owns its state. Expose checked leases to Chapel and Fab. Keep atomics and driver calls inside this runtime. |
| CPU and GPU math, sampling, optimization steps | C99 reference and CFabric device C | Lower both Chapel and Fab operations to the same kernel interfaces. Use architecture-specific implementations for proven bottlenecks. |
| Ownership tests and small binary validators | Typed Forth pilot | Named words with short stack effects make resource transfers checkable. Keep it as a test tool unless it simplifies a real validator. |

### Chapel pilot and remaining gaps

**Use standard Chapel.** Treat the subset as a delivery sequence. Keep
CFLLM-specific tensor formats, device leases and provider policies in
libraries. Test portable examples unchanged with upstream Chapel and
CFabric outside the product build. Track assumptions about unstable GPU
APIs separately. A missed optimization must not reject valid Chapel.

Start the compiler work alongside the gateway. The sibling compiler roadmap
is in `../cfabric/src/frontend/chapel/PLAN.md`. CFabric now has a dedicated
Chapel frontend. Run `./cfabric --parallel=4 --explain-parallel examples/chapel/relu.chpl`
from that checkout. On Linux ARM64 the borrowed FP32 array procedure ran
with four active workers and zero mismatches across 1,048,579 elements.
The compiler also supports local rectangular domains, basic promotion,
indexed writes, scalar C exports and direct sum reductions. See its
`docs/chapel.md` for current limits. This proves CPU execution only.
No CFLLM release
depends on full Chapel compatibility.

**First comparison.** Compile the same ReLU, dot product, RMSNorm and
linear projection through Chapel, Fab and C. Start with the [existing
benchmarks](cfab/bench/README.md). Use one ABI for views and one executor
with a shared worker budget. Preserve shape, stride, access, reduction and
placement information until scheduling. Measure identical schedules first,
then the best legal schedule for each frontend. Compare code clarity,
rejected mistakes, scratch space, transfers, throughput and p99 latency.
Verify both the one-token and prompt cases.

**Adoption rule.** Use Chapel for operations that meet the same correctness,
memory and performance requirements as the tuned baseline. Keep specialized
kernels behind the ABI where needed. Before adopting Chapel for service work,
repeat the bounded V pool tests and require cancellation and shutdown under
load. Add Fab syntax when a concrete model is clearer or a safety check
becomes enforceable. A new frontend should never force a model rewrite.

| CFLLM need | What still has to be built or verified | Owner and first proof |
|---|---|---|
| Parallel arrays and math | General slices, promotion across views, reduction intents, task captures and joins in CFabric | Chapel frontend and shared IR. Compare every output, verify actual workers, reject invalid views and inspect SIMD tails. |
| Quantized inference | Packed formats, scales, symbolic shape constraints, accumulator precision, fusion and tiles | Tensor library and scheduler. Run a grouped projection with an odd final group without materializing dense weights. |
| Stateful decoding | Paged KV leases, prefix sharing, speculative rollback, ragged batching and device completion | Runtime. Cancel after submission and verify that no page is reused until its final reader completes. |
| Heterogeneous hardware | CPU dispatch, resident buffers, device events, tuned kernels and per-device capability checks | Backends. Run the same fixtures on Linux and macOS ARM64/x64 where available, then NVIDIA, AMD and Apple GPU paths. Apply the [build policy](#what-only-cfabric-means) separately to each. |
| Multi-device execution | Shard placement, peer transfers, collectives, ordering and failure recovery | Runtime. Compare a two-device sharded projection with a single-device oracle and inject a failed transfer. |
| Remote inference and reasoning | Provider capabilities, effort mapping, SSE, deadlines, backpressure and routing policy | [Gateway](#serving-and-routing). Test two providers with incompatible effort levels and a disconnect after the first token. HTTP providers cannot participate as Chapel locales. |
| Model acquisition | Hugging Face revision pinning, resumable downloads, integrity checks, tokenizer and shard validation | [Loader](#from-a-model-id-to-a-token). Interrupt a pull, resume it and reject a corrupt shard before publication. |
| Fine-tuning | Backward operators, optimizer state, activation checkpointing and adapter isolation | [Training library](#fine-tuning). Check LoRA gradients and resume a checkpoint reproducibly. General automatic differentiation can follow. |

Chapel's [parallel constructs](https://chapel-lang.org/docs/language/spec/data-parallelism.html)
can express much of the computation. CFabric must implement the selected
semantics. The engine owns model formats, service policy and asynchronous
resource lifetimes. Upstream [GPU support](https://chapel-lang.org/docs/technotes/gpu.html)
covers NVIDIA and AMD. A Chapel-to-Metal path in CFabric needs its own
execution tests. Apple Silicon CPU results establish only CPU coverage.

### What model authors should write

The following is proposed Fab syntax. It is a compiler design target, not runnable code. The first example describes one grouped-query attention block. Linear layers own any biases. The cache argument gives this call exclusive access to the layer's reserved slots.

```text
block(x: Tensor[T, H], w: read Weights, cache: mut LayerSlots, pos: read Positions):
    h = rms_norm(x, w.input_norm)
    parallel:
        q = rope(linear(h, w.q), pos)
        k = rope(linear(h, w.k), pos)
        v = linear(h, w.v)
    cache.append(k, v)
    y = x + linear(causal_attention(q, cache, pos), w.out)
    z = rms_norm(y, w.post_norm)
    return y + linear(silu(linear(z, w.gate)) * linear(z, w.up), w.down)
```

Here `parallel` declares independent branches with a join. It permits a single fused QKV projection, three scheduled operations or serial execution for tiny inputs. The compiler must reject a branch reading another branch's unfinished result. Keep tile sizes, vector widths, device queues and buffer placement in a separate schedule. Inspect the selected schedule with an extension of `--explain-parallel`.

```text
project(x: read Tensor[M, K], w: read Tensor[N, K], out: write Tensor[M, N]):
    parallel for rows, cols in tiles(out):
        out[rows, cols] = reduce_sum(k in 0..K, accumulator=f32):
            outer(x[rows, k], w[cols, k])
```

Require matching dimensions, disjoint writes, bounded tail tiles and explicit reductions. Check static shapes at compilation and dynamic bounds when binding a batch. Reject unproven overlap or require a checked split. Provide a reproducible reduction order for reference tests. Floating-point reassociation needs an explicit numerical policy. CPU schedules distribute tiles to persistent workers and SIMD lanes. GPU schedules map them to blocks and cooperative lanes. Keep intermediate tiles in registers or local memory where possible.

### Concurrency and failure handling

| Scope | Owner and synchronization | Failure rule |
|---|---|---|
| Request | One supervisor owns the deadline, stream and child tasks. Child handles must be joined or moved to another scope. | Cancellation stops admission and signals children. Only the supervisor can publish a terminal event. |
| Queue | Bounded channels carry IDs, generation numbers and owned descriptors. Reserve capacity for cancellation and completion. | A full queue applies backpressure. Never block a worker waiting for space in a queue only it can drain. |
| Batch | One worker mutates slot state and page tables. Readers share immutable pages. | Discard stale generations. A cancelled slot remains reserved until readers finish. |
| CPU | One persistent pool per configured CPU budget. Workers consume disjoint tiles and combine partial reductions at a join. | Nested parallel work shares the pool or runs inline. No per-token thread creation. |
| GPU | Submission moves a buffer lease into an event. Completion returns it to its owner. | Client disconnect cannot free in-flight storage. Quarantine outstanding leases on device failure until teardown establishes safety. |

Check these rules at the shared runtime boundary and statically in each frontend where possible. Model a buffer as owned, shared-read, exclusive-write or in flight. A submitted operation returns a single-use completion handle. Reject double release, use after submission, escaping a scoped borrow, simultaneous overlapping writes, divergent workgroup barriers and unjoined tasks. For dynamic page IDs the runtime verifies generation and access at submission. C ABI calls need explicit access and completion contracts. Typed Forth's local borrow checker provides useful negative tests, but it does not prove cross-thread or device safety.

Start with ordinary bounded queues using mutexes and condition variables. Protect predicates with the same mutex, recheck after waking and wake blocked senders and receivers on close. Hold no locks over I/O, device waits or callbacks. Only replace a measured bottleneck with atomics. Document publication and reuse ordering and test on ARM64 and x64. Keep a single-threaded executor for deterministic replay.

### What the current compiler can express

Linux ARM64 probes against `../cfabric` 1.6.0 used disposable sources. The acceptance criteria below distinguish language semantics from successful compilation.

| Mechanism | Layer and scratch fixture | Size | Observed result |
|---|---|---|---|
| V `spawn`, channels and `.wait()` | Host orchestration, `stress.v` | 30 lines, 32,768 messages | One producer and two workers, capacities 1, 4 and 64. All nine native runs returned count 32,768 and sum 536,887,296. Explicit receives worked. Iterating directly over a channel failed to compile. |
| Typed Forth slices | Resource checks, `borrow.tforth` | Four one-line programs | Accepted a borrow ending before release. Rejected copying an owner, dropping a borrowed owner and copying a mutable view. |
| Ada task body | Host concurrency, `job.adb` | 10 lines | The numeric example ran. The task-body probe failed compilation. CFabric's `src/micro/micro_ada.c` does not provide Ada tasking. Borrow the idea of protected state and guarded operations. Defer an Ada runtime. |
| C `--parallel=4` | Loop extraction, `tests/core/parallel_alias.c` | Four reported loops | Serial and parallel checksums matched, but all four loops were reported serial on this build. Correct output alone does not demonstrate parallel execution. |

V's direct executable command tried to invoke `cc`. Compiling with `cfabric -c -o stress.o stress.v` then `cfabric --link -o stress stress.o` worked with an empty PATH. This proves a standalone Linux ARM64 path. Before adoption, exercise C interop on every host and measure long-running memory use. CFabric's `src/frontend/v/ROADMAP.md` describes retained worker results. Avoid spawning a thread per request. Keep the C queue implementation available until V passes.

CFabric's `src/ir/parallel_dispatch.inc` currently creates and joins pthreads per parallel invocation and runs competing work inline when its global lock is busy. Add an executor interface that accepts an existing pool and a bounded thread budget. Compare it with the current dispatcher on tiny decode, large prefill and concurrent requests. Keep Rust on the parser shortlist if its runtime costs improve. A new frontend must demonstrate a clearer implementation or catch a failure that the current options miss.

### Acceptance tests for the language work

1. Write one projection and one decoder block with a C oracle. Run single-thread, pooled and device schedules against identical inputs. Include odd dimensions, empty batches, aliasing and repeated page IDs. Verify rejection of invalid programs as well as numerical output.
2. Run the V pool with queues of capacity one, slow consumers, producer failure and cancellation at every handoff. Compare exact ID sets with a serial run. A count and checksum can miss duplicate work. Require bounded shutdown, no lost wakeups, no residual handles and stable memory across repeated cycles.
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

The CPU test used two FP32 arrays offset by one float. For indices `i = 1..n` inclusive, set `a[i] = i % 21 - 10` and `b[i] = i % 7 - 3`. The exact sum of products at length 131,073 is 524,261. Times are medians of seven runs of 1,024 calls on CPU 6 at that length using process CPU time. The CUDA test used seven groups of 1,024 launches with resident buffers and one stream synchronization per group. These warm microbenchmarks ran with variable clocks. They establish a vectorization opportunity and a working port, with no comparison against a production engine. Recreate these disposable probes as permanent tests in milestone 0.

| Fixture | Layout | Count | Size or shape | Existing reference |
|---|---|---:|---|---|
| Dot product | Empty, tails, full vectors, long row | 8 | 0, 1, 31, 32, 61, 2,048, 4,097, 131,073 elements | CFabric `tests/programs/15_simd_autovec.c` plus the new exact cases |
| Qwen4 effort | Thinking unset, false or true crossed with effort unset, off, low, high or xhigh | 15 | 11 valid, 4 conflicts | Cached `encoding_qwen4.py` and Thor `check_answers.py` |
| Greedy finish | 61 partial maxima per row | 4 | 1, 3, 8, 64 rows | Thor `kernels/qwen4/tuning/bench_greedy.py` |
| Captured PTX | Triton, CuTe, FlashInfer | 248 + 12 + 2 | Smallest files 5,058 / 5,206 / 6,810,390 bytes | Thor `kernels/qwen4/index.json` and PTX scan |

**Build findings.** A single C translation unit emitted ELF and Mach-O executables for ARM64 and x86-64 without a child linker. Only Linux ARM64 ran here. Keep normal modular sources and generate one build-only C file with includes where multi-file linking fails. The ARM64 Linux internal linker accepted a C source and a precompiled Fab object. The same cross-link test failed for macOS and x64. Direct Fab executable output and some object links invoked `cc` as a linker driver. Prefer the Fab runner for generators. Test `dlopen` with typed bindings for optional libraries. The internal Linux link omitted the requested `libcfabric` dependency in one probe, while explicit runtime loading passed CFabric's CUDA device-buffer, FP16/BF16 matrix and batch tests.

## Proposed source tree

```text
include/cfllm.h               opaque handles, options, streaming events, cancellation
src/{cli,api,net,router}/     request handling, endpoint pools, admission
src/{hub,formats,text}/       snapshots, safetensors, tokenizers, chat formats
src/models/{qwen2,qwen4}/     weight names, graph construction, state requirements
src/{engine,memory,train}/    batches, execution, cache pages, optimizer
src/backends/                 device discovery, queues, buffers, events
kernels/ref/                  scalar oracle for every operation
kernels/cpu/{arm64,x64}/      packed layouts and vectorized kernels
kernels/{cuda,hip,metal}/     specialized prefill, decode and backward operators
tools/                        Fab generators and C import and validation tools
tests/{abi,models,api,ops}/   small fixtures, differential tests, failure cases
bench/{traces,kernels,serve}/ replay clients and raw results
```

Use ordinary C functions, typed structs and explicit lifetimes. One header owns each interface. Keep backend conditionals in device discovery and registration. Pass fixed-width IDs, sizes, strides and borrowed spans across boundaries. Use checked 64-bit byte arithmetic and explicit alignment. Document where in-place operations are legal. Apply `restrict` only when inputs and outputs cannot overlap.

## Serving and routing

1. **Start as a gateway.** Implement `GET /v1/models` and [`POST /v1/chat/completions`](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) with JSON and streaming, request IDs, usage, stop reasons, tool-call deltas, errors and cancellation. Add `POST /v1/completions` and the text and tools subset of `POST /v1/responses` with its own event types. Publish a field-by-field compatibility matrix. Reject unsupported fields explicitly.
2. **Normalize once.** Keep messages and tools structured until a route is chosen. Register local CPU workers, one worker per GPU and multiple named remote pools. Each entry declares model aliases, actual revision, adapter, capabilities, context, effort mapping, concurrency, timeout and credential reference. A remote entry adds a base URL, upstream model ID, health probe and connection pool. Expose a local-only policy. Allow remote execution only for explicitly configured model pools.
3. **Resolve reasoning per model.** Preserve omission separately from explicit `none`. Normalize Chat's `reasoning_effort` and Responses' [`reasoning.effort`](https://developers.openai.com/api/docs/guides/reasoning). For the inspected Qwen4 profile map `none` to `off`, preserve `low`, `high` and `xhigh`, and default to `high`. Accept the existing launcher's `chat_template_kwargs` on its compatibility route. Reject conflicts. A request for `medium` needs a model supporting it or a clear 400. Never approximate effort by truncating the answer.
4. **Filter, then score.** Filter by requested model, tenant policy, adapter, tools, effort, context and live capacity. Estimate finish time from queue delay, network round trip, uncached prompt tokens divided by prefill rate and expected generated tokens divided by decode rate. Maintain rates per model, device and length bucket. Prefer a reusable prefix when that reduces predicted time. Bound queues, enforce fairness and deadlines, and return overload with retry guidance.
5. **Protect the stream.** Pin the chosen worker for the request. Retry only when the upstream has demonstrably declined the request or the connection failed before submission. Never splice generations. Propagate disconnects, cap slow-client buffers and open a circuit breaker on repeated upstream failures. Test fragmented SSE, split UTF-8, remote 429s, stalled streams, partial tool calls and cancellation during prefill.

Use nonblocking sockets with epoll on Linux and kqueue on macOS. CFabric's `src/runtime/http/http_core.c` currently returns a complete string per handler. Reuse its routing ideas where useful, with an incremental response writer for SSE. Bind to loopback by default, support API keys and a TLS termination point, verify [outbound certificates and hostnames](https://curl.se/libcurl/c/CURLOPT_SSL_VERIFYPEER.html), and keep credentials and prompt bodies out of logs.

## From a model ID to a token

**Acquire.** `cfllm pull owner/model@revision` resolves a commit using the [Hub API](https://huggingface.co/docs/hub/en/api). Reuse [existing snapshots and blobs](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache) read-only. Download missing configuration, vocabulary, index and referenced shards into a private cache. Support gated downloads, bounded parallelism, resume with revision checks, size and digest verification, atomic publication and offline mode. Strip credentials on cross-origin redirects. Never execute repository code.

**Validate.** Start with a tiny deterministic decoder and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main). Support single and sharded [safetensors](https://github.com/safetensors/safetensors#format). Reject duplicate names, missing shards, invalid offsets, overlaps, unsupported quantization and impossible shapes before allocating device memory. Map weights read-only and pack once per device layout. Key derived files by source digest, layout version, precision and target. Test Unicode, special tokens, templates, stop sequences and streaming detokenization against frozen token IDs.

**Prove one forward pass.** Implement embedding lookup, RMSNorm, QKV projection with bias, rotary positions, causal grouped-query attention, residuals, SwiGLU, final normalization and vocabulary projection. Start with FP32 accumulation and greedy selection. Compare each layer and require cached single-token decode to match full recomputation within tolerance. Then add seeded temperature, top-k and top-p sampling, BF16/FP16 storage and packed INT8/INT4 kernels with separate accuracy budgets.

**Plan once.** A model builder resolves names to tensor IDs and emits a flat list of operations, buffer offsets and kernel handles. Compute scratch lifetimes and select variants at load or warm-up. Keep batch counts, token IDs, positions, page indices and active slots in contiguous arrays. Maintain a separate arena for request metadata. No file I/O, JIT compilation, general allocation, string lookup or device-wide synchronization in steady-state decode.

**Schedule.** One worker owns its queues, device context and page allocator. Continuously batch decode steps with token-budgeted chunks of prefill. Reserve memory for weights, scratch, active KV pages, recurrent state, speculative work and headroom before admission. Use immutable, reference-counted prefix pages with copy-on-write tails. Key reuse by isolation domain, model and adapter revisions, token prefix, positions, execution settings and layout. Pair KV pages with matching convolution and recurrent checkpoints. Release buffers after the last device event, including on cancellation.

**Place computation.** Start with whole-model placement per request. Keep weights, KV, sampling and intermediate activations resident on the selected device. On CPUs use a persistent worker pool and partition by output tiles. For models exceeding one device, plan contiguous layer groups across CPU and GPU or multiple GPUs, account for transfer costs and overlap copies. Add tensor parallelism only after measuring interconnect and collective costs. Remote endpoints handle complete requests.

## Hardware and kernel roadmap

| Target | First implementation | Qualification |
|---|---|---|
| Linux ARM64 and macOS Apple Silicon | Scalar C, then NEON, packed GEMV for decode and tiled GEMM for prefill | Run tail, alignment and mixed-precision tests on Thor and an Apple CPU. Gate dot-product, BF16 and wider extensions on detection and correct code generation. |
| Linux and macOS x86-64 | Portable C and SSE2 baseline, then feature-dispatched AVX2/FMA and wider paths | Run binaries on real x64 hosts and check fallback on a machine without optional instructions. |
| NVIDIA on Linux ARM64 and x64 | CFabric PTX, resident arguments, streams and `cf_cuda_launch_device` | Start on Thor and repeat on a discrete GPU. Verify nonuniform MMA fragments, packed weights, graph replay and driver compatibility. |
| AMD on Linux x64 | HIP backend, resident buffers, batched submission and wave-specific reductions | Validate on an actual Radeon or Instinct device. Benchmark transfers, wave size and matrix operations independently. |
| Apple GPU on macOS ARM64 | Metal backend, shared memory where appropriate, batched command buffers | Validate on Apple Silicon. Measure synchronization, memory pressure and SIMD-group tiling. |

Select kernels by operator, architecture features, dtype, packing, shape bucket, stride and alignment. Keep the portable path for unsupported shapes. Separate bandwidth-limited decode from compute-heavy prefill. Profile bytes per token, achieved bandwidth, queue gaps and launch count before changing a kernel. Tune offline and persist winners by device, driver and compiler version.

### Replacing the Thor stack

The requested `../../vllmthor` was absent. The provisional reference is `../../vllmqwen` at `f289bb3`. Its scripts, checks and traces are migration inputs only. Confirm the intended deployment and record a profile manifest before cutover. The FP8/MTP kernel capture and the NVFP4/DFlash2 serving profile use different weights and execution paths.

1. Inventory each launcher, model ID, API alias, context limit, template, tokenizer, tool parser, quantization and draft. Keep unsupported profiles behind the gateway. Start with the full `run-qwen4-good.sh --original` text profile. Track the default Qwen3.8 launcher and other models separately. Require explicit coverage for vision and other modalities before retiring their routes.
2. Use `kernels/qwen4/index.json` for provenance, source, warp counts and scratch requirements. All 262 captured PTX modules target `sm_110a`. None exports a `cf_k_N` entry. Of these modules, 184 reference Y or Z indexing registers and 103 of 248 Triton variants declare more than 16 KiB shared memory. CFabric's current launcher uses two device pointers and a one-dimensional grid. Port algorithms into CFabric C and retain the original outputs as references.
3. Record licensing, revision, input layouts, reference outputs and timings before each port. First reproduce the one-warp `overrides/greedy` reduction including earliest ties, signed zero, infinities, subnormals and upstream NaN handling. Then rank hot operators using a live trace. Prioritize fused normalization and packing, small projections, routed experts, paged sparse attention and recurrent updates by time saved per request.
4. Exercise the cached `RadixArk/Qwen4-35B-A3B-NVFP4` snapshot `7d83fac3c8f0` as a loader test. Its index contains 124,267 entries across 11 shards. Implement its native `tiktoken.model` encoding, chat and tool rules, hyperconnections, per-layer embeddings, 30 linear and 10 full-attention layers, and 8-of-256 expert routing. A generic dense decoder cannot run this checkpoint.
5. Validate the target alone. Add the cached DFlash2 draft `cb9d9b218715` with its target hidden-state taps, then verify every proposal against the target. Restore KV and recurrent state on rejection. Measure accepted tokens per step and verification cost. Keep shortlist experiments on the draft. Changing the target vocabulary or expert count requires a separate quality report.

At 524,288 tokens, dense FP8 KV for the ten full-attention layers alone would cost **5 GiB per sequence** (10 layers × 2 for K and V × 2 KV heads × 256 values × 1 byte × 524,288). Budget sparse indices, recurrent checkpoints, draft state, scales and fragmentation separately. Test one full window and four concurrent sessions independently before claiming four full windows fit.

## Fine-tuning

Start with supervised LoRA on the small dense model. `cfllm tune` reads JSONL chat data using the serving tokenizer, masks non-target tokens, freezes base weights and trains selected projections. Implement backward operators for activation gradients through frozen layers, adapter gradients, cross-entropy, gradient accumulation, clipping and AdamW with FP32 state. Limit memory through activation checkpointing. Schedule training in a separate worker with explicit resource reservations.

Check gradients by finite differences on a tiny model, overfit a small fixture, monitor held-out loss and test deterministic resume including optimizer, random state and data position. Export [PEFT-compatible adapter weights and configuration](https://huggingface.co/docs/peft/en/developer_guides/checkpoint) with the base revision. Test loading, batching, unloading and rolling back two adapters without cross-contaminating prefix caches. Add quantized-base LoRA, full-weight training and asynchronous fine-tuning job endpoints in stages as memory and correctness permit.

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

| Milestone | What ships | Exit test |
|---|---|---|
| 0. Reproducible build | Pinned compiler, trace audit, C ABI, Fab generator, V pool, ownership tests and replay format | Rebuild without host compilers, reproduce the tables above and mark each platform as emitted, run or benchmarked. |
| 1. Gateway | `cfllm serve` with two remote pools and the current Thor server behind a model alias | Stream, cancel, handle overload and exercise every effort mapping without leaking a local-only request. |
| 2. First local model | `pull`, `inspect`, `run` and CPU serving for the tiny fixture and Qwen2.5 | Pull once, restart offline and match token IDs, per-layer reference values and greedy output through the API. |
| 3. Local performance | Chapel and Fab projection comparison, persistent pool, continuous batching, paged KV, CPU SIMD, CUDA execution and `cfllm bench` | Run the same model on CPU and GPU, report warm and cold results, and prove steady-state allocation and transfer budgets. |
| 4. Parallel workstreams | Thor model ports, HIP and Metal qualification, LoRA on the small model | Graduate each independently on real hardware. Validate long edits, device parity and adapter round trips. |
| 5. Cutover | Profile-by-profile migration, dashboards and rollback | Replay approved traffic, canary each alias, drain old sessions and restore the old route on any failed gate. Retire a launcher only after its full compatibility checklist passes. |

### Changes worth making in `../cfabric`

* **First, close build gaps.** Turn the mixed-object, dynamic import and x64 cross-link failures into small linker tests. Add a mode that fails on any external tool invocation. Keep the single-unit build available until native multi-file tests pass.
* **Extend the Chapel numerical subset.** Add checked array interop, views, task intents and compatibility fixtures. Share scheduling with Fab. Preserve the existing MicroChapel examples.
* **Track measured code generation.** Compare `src/frontend/fab/fab_synth.c` with the counted-loop recognition in `src/frontend/c/c_synth_par.inc`. Preserve reduction semantics, aliasing and tails. Require vectorized output and throughput near the C case before moving any numerical loop to Fab.
* **Extend device support from traces.** Start with `include/cf_cuda.h`, `src/gpu/gpu_ptx.inc` and `src/gpu/gpu_runtime.c`. Test multidimensional grids, configurable shared memory, integer warp reductions, asynchronous events and missing FP8/NVFP4 operations against individual ports. Give HIP and Metal equivalent buffer lifetimes and completion semantics. Track strict device binary generation as a separate feasibility project.

Every compiler change needs a reduced correctness fixture, emitted-code check and before/after workload result. Keep model-specific layouts, thresholds and scheduling in CFLLM.
