# Qwen4 reuse and CUDA waits on Jetson AGX Thor

After the [layer profile](thor-layers.md), this study separates
[work that can start early](#what-can-run-early) from
[measured stream waits](#where-the-stream-waits). The follow-up
[expert routing comparison](thor-routing.md) changes verification width
and tests GPU replay on the same code prompt.

## Paired HTTP results

From CFLLM `1764f19` to `fe31ffd`, the candidate won all five warm
pairs for each of the following workloads. Both builds returned identical
text in every pair, including warmup. The benchmark uses a single request
in flight, temperature zero and eight target experts. It includes HTTP
and prompt processing. Clocks, peak memory and sustained concurrency
were not controlled or measured.

| Greedy workload | Baseline median (range) | Candidate median (range) | Change |
|---|---:|---:|---:|
| Exuo DFlash2, 4 in and 48 out | 36.99 (36.21–37.44) tok/s | 39.82 (39.64–40.62) tok/s | +7.7% |
| Full MTP, 4 in and 48 out | 37.41 (37.05–37.70) tok/s | 39.82 (39.45–40.14) tok/s | +6.4% |
| Exuo, 128 in and 1 out | 1,740 (1,739–1,770) ms | 1,402 (1,389–1,421) ms | −19.4% |

In a separate live comparison, Exuo DFlash2 on 19969 measured 39.85 tok/s
and the existing vLLM service on 8000 measured 126.69 tok/s. All completions
differed. Checkpoint, prefix caching, routing and speculation were not matched.
CFLLM still trails the live service and the 100 tok/s goal.

Use CFabric `c8a742f85` for the baseline and `a6312fc5e` for the candidate.
The latter includes the in-place Chapel CUDA lowering first tested as
`bbb2e8a02`. No SDK link dependency was added. The test binary only lists
libc and libm in `readelf -d`. CUDA still requires the installed NVIDIA driver
and coherent host memory. The host exposed 14 ARM64 cores and one Thor GPU.
No separate TPU was detected on PCIe, USB or the accelerator device nodes.

Run one profile at a time in each build, using 19961 for the baseline and
19962 for the candidate. The one-token case uses the Exuo profile.

```sh
./cfllm --cuda --dflash -p "$PORT" etc/qwen4-exuo.toml
# Or
./cfllm --cuda --mtp -p "$PORT" etc/qwen4.toml

# From another terminal
./tools/bench-qwen4.sh --pairs 19961 19962
./tools/bench-qwen4.sh --pairs 19961 19962 1 "$(printf ' the%.0s' $(seq 1 128))"
```

[HTTP samples](thor-reuse-samples.csv) include round zero, followed by
five pairs in alternating order. Use `result`, `result128` and `live` for
the numbers above. The default prompt is `def fibonacci(n):`. The
one-token workload times the full request, with no tool-template cache
hit. The intermediate series are diagnostic. Do not add their gains.

| Series | Change under test |
|---|---|
| wide | Rejected eight-row DFlash verifier against the previous four-row path |
| split, prompt128 | `1764f19` to `6a5161b`, eight-row prompt with short speculative checks |
| perm, overlap, mlp | Successive changes through `72cdb3f`, `eee6684`, `f8f8ec1` |
| ple, cache, dense | Successive changes through `77f6d2e`, `a064af7`, `0fe26d1` |
| final, final128 | Earlier cumulative pair through `30bad2c`, before further CPU and GPU overlap |
| hc | `ff3ec18` to `7c35d18`, queued residual and normalization |
| queued | Experimental cross-layer submission before adding first-use and KV capacity guards |
| both | `5bbcca5` to the second queue at `fe31ffd` |

The last PLE MTP pair overlapped another correctness run. The second queue
MTP series includes a 22.67 tok/s outlier during offline analysis.
The isolated queue changes have mixed effects on latency. See the counts
below for the work eliminated.

## What can run early

The GPU has a single ordered worker stream. It needs no per-layer CPU
mutex. The CPU projection pool uses a condition variable and the server
has a routing lock. Neither serializes every warm CUDA layer. The
context-wide synchronization in the Stories path follows the one-time
weight upload. A stream wait normally includes time while the GPU is
computing, so adding its duration to kernel time double-counts work.

* CPU lanes fault in the six mapped views of each new NVFP4 expert before
  submission. Dispatch to the pool at four or more new experts. Warm
  routes reuse the bindings and never enter the pool. While CUDA runs the
  routed gate/up and down grids, the host activates the shared expert.
* The CPU prepares the following attention layer during the current
  expert grids. A forward call owns the launch slots and packed pointer
  tables across the boundary. Keep the wait before PLE, final output,
  first-use setup and new KV allocations.
* The other half of the chain queues full attention or DeltaNet through
  the next mixer and waits for router scores. Its arguments and projected
  inputs live in a single worker buffer of about 386 KiB. Validation
  errors drain the stream before the caller can release or reuse inputs.
  The next token's routing still depends on the preceding hidden state.
* On ARM64 the CPU evaluates the original four injection scalars per row.
  The CUDA residual kernel adds each block, normalizes four 2,048-wide
  streams and feeds the next projection in device scratch. It reproduces
  eight ARM64 accumulators, the pairwise additions, square root, division
  and BF16 affine FMA. The checkpoint comparison matched all 6,938,480
  bytes of target logits and draft features against the synchronous build.

[Fresh-process tests](thor-first-use.csv) alternated the CLI in ABBA order
twice per variant with `--cuda --dflash -n 48 run etc/qwen4-exuo.toml` and
the code prompt. This includes first touches in inference, with the
filesystem cache left alone. Parallel preparation of all views before
launch (`gatesonly`) improved the median from 24.46 to 27.34 tok/s with
eight CPU lanes. Faulting down pages while gate/up was running lost time
with both one lane (`asyncwarm`) and eight (`parallel`). Both were discarded.

An unguarded experiment hit CUDA error 700 during first prefill under
Nsight. Two repeats and Compute Sanitizer did not reproduce it. The cause
remains unconfirmed. The guarded version excludes that overlap on the
first tile and when the next attention needs larger KV storage. Four
guarded traces and the checkpoint boundary test passed before extending
the queue through the MLP input projections.

## Reuse and arithmetic

* Eight prompt rows share BF16 weights. A full eight-row speculative
  verifier dropped from 36.93 to 33.53 tok/s when an early rejection
  wasted the second half. Keep four rows for DFlash2 and two for MTP.
  A separate experiment lowered the fallback threshold from ten to eight
  committed tokens over four tiles. It gave no consistent gain across
  code, poetry and science prompts. The original threshold remains.
* Cache validated mixer, DeltaNet, n-gram and convolution views with the
  checkpoint. Precompute the 960 double-precision negative exponentials
  of fixed log decay weights. Decode scaled FP8 n-gram bytes through a
  table, touching only selected shards. Batch PLE projections between the
  ordered hash and convolution passes. Reset checkpoint caches on load.
* DFlash2 proposals use the Chapel SwiGLU GPU kernel with PTX
  `ex2.approx.f32`. A near tie can change a proposal. The target still
  determines each accepted token. Gate and up results for eight rows
  occupy 384 KiB together and stay in device scratch until down consumes
  them. There is one completion for the whole MLP.
* Register byte permutes replace per-nibble NVFP4 lookups. Preserve which
  product rounds before the FP32 FMA. A cancellation regression catches
  a sign change. All 262,144 output bytes matched for four rows of eight
  experts. The [isolated samples](thor-reuse-kernels.csv) show 625.81
  to 561.67 µs median. An offline native FP4 variant took about 608 µs
  and the driver failed to load its PTX reliably. It was discarded.

[Offline SASS counts](thor-reuse-codegen.csv) from
`python3 tools/thor-codegen.py` cover 25 CFabric kernels and eight NVCC
adapters assembled for sm_110. All had zero spills. The eight-row BF16
kernel used 96 registers per thread versus 128 for NVCC. The gate/up and
down kernels cut static global or generic load counts from 94 to 61 and
47 to 30. NVCC still emitted fewer total instructions for those two.
Static counts do not measure memory transactions or driver JIT time.

## Compressed key reuse

Dense CUDA attention derives its consecutive offsets directly through
2,051 positions. This eliminates the quadratic list construction and
validation for dense prefixes. Skip the 512 unused index query channels
but always build the 128 key channels for future positions. The attention
math itself still scans visible keys.

Above that limit each warp reuses one compressed key across up to eight
queries with individual causal limits. Reuse up to 8 MiB of growing score
scratch across layers. Split tiles crossing 65,536 tokens to preserve the
original reduction on each side. In an early experiment switching directly
to the warp scorer changed rankings at positions 2051 and 2056 (zero-based).
Below the cutoff the new CUDA kernel reproduces the four NEON accumulators
and two pairwise additions seen in `objdump -dr build/qwen4.o`.
Tests check FP32 scores byte for byte and cross the first sparse query
on the real checkpoint.

| Input history | Eight single CUDA calls | One eight-row grid | Speedup |
|---|---:|---:|---:|
| 131,072 tokens | 1,005.1 µs | 384.8 µs | 2.61× |
| 1,048,576 tokens | 7,319.4 µs | 3,030.7 µs | 2.42× |

These are medians of [three synthetic index trials](thor-reuse-kernels.csv)
from `make bench-attention`, each averaging ten alternating pairs through
completion. The host heap, attention and the rest of the model are excluded.
The exact scorer still evaluates every completed group. Its cost grows
linearly per query and quadratically over an entire growing prompt. Dropping
candidate groups would need a separate quality and ranking evaluation.

```sh
make check-qwen4-cuda check-qwen4-verify check-qwen4-prefill check-dflash-window check-qwen4-mtp
./build/qwen4-prefill-test "$HOME/.cache/vllmqwen/qwen4-exuo/target" --cuda --boundary
./tests/dflash.sh --cuda
python3 tests/check-parallelism.py
```

## Where the stream waits

[Trace samples](thor-reuse-traces.csv) use the four-token code prompt
and 48 generated tokens. The profiling copy of the CLI called `q_run`
twice with the same arguments in a single process. Both calls used
nine draft blocks, 12 verification tiles and ten serial steps. Counts
include prompt work and are per request. Durations span the second
request from just after the first greedy head reduction to the last
kernel. They include tracing overhead. There are no explicit CUDA copy
records in these traces. Coherent host memory still carries traffic.

| Revision | Kernels | Waits | Decode span, ms | Kernels running, ms | Between kernels, ms |
|---|---:|---:|---:|---:|---:|
| `72cdb3f` | 15,084 | 4,132 | 1,198.8 | 1,052.0 | 146.8 |
| `effe487` | 15,090 | 4,048 | 1,156.9 | 1,021.3 | 135.6 |
| `7c35d18` | 16,884 | 4,048 | 1,157.1 | 1,058.0 | 99.1 |
| `5bbcca5`, median of four | 16,884 | 3,212 | 1,155.7 | 1,049.9 | 103.0 |
| `fe31ffd`, median of three final repeats | 16,884 | 2,332 | 1,137.1 | 1,046.1 | 91.4 |

The first three lines are single traces. The final repeats are `after1`
through `after3`. The CSV also records the earlier `both` trial with
104.1 ms in gaps. Medians are taken independently. The 84 fewer waits
between the first two builds came from 45 draft MLPs and 39 PLE waits.
Across 22 warm target calls, 38 expert boundaries and 40 attention
boundaries per call saved 1,716 further waits. All 836 transitions from
expert mix into the next layer together fell from 28.1 ms to 2.1 ms.
The new residual kernels themselves took about 23 ms per request.

To inspect the normal CLI, use these commands. This captures a fresh
process. On the two-request profiling copy add `--skip 16884` to the
analysis command after confirming that the first request launched
exactly that many kernels.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  --output=thor ./cfllm --cuda --dflash -n 48 run etc/qwen4-exuo.toml 'def fibonacci(n):'
python3 tools/thor-waits.py thor.sqlite --decode
```

Even removing every measured gap leaves over a second of kernel time.
At 100 tok/s there are only 480 ms for all 48 delivered tokens.
The last warm traces spent about 426 ms in BF16 projections excluding
the head, 106 ms in the head and 359 ms in routed gate/up and down.
The next high-value tests are to reuse weights across accepted rows
with similar expert routes and measure tensor-core projections on those
groups. Keep a separate numerical comparison for every change in
accumulation order. Smaller opportunities include overlapping the
DeltaNet decay calculations with QKV and computing the next draft's
independent position terms before its attention waits.
