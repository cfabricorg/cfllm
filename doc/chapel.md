# Chapel models and kernels

For code that runs today, see [current evidence](#current-evidence),
[CPU measurements](#measuring-cpu-kernels) and [CUDA projection tuning](#optional-cuda-projection-tuning).
The first sections describe the intended model API and scheduling rules.

Keep model operations, training and specialized kernels in CFLLM.
Put reusable Chapel features and optimizations in [CFabric](cfabric.md).
Check portable fixtures with upstream Chapel outside the
[product build](PLAN.md#what-only-cfabric-means).

## Model notation

The following decoder block sketches the intended library API. It depends on
procedures, records and array operations that still need implementation in
CFLLM and CFabric. The caller reserves the cache slots for this layer first.

```chapel
proc forward(const ref x, const ref w, ref cache, const ref pos) {
    const h = rmsNorm(x, w.inputNorm);
    const q = rope(linear(h, w.wq), pos);
    const k = rope(linear(h, w.wk), pos);
    const v = linear(h, w.wv);
    cache.append(k, v);

    const a = attention(q, cache, pos);
    const y = x + linear(a, w.wo);
    const z = rmsNorm(y, w.postNorm);
    const gate = silu(linear(z, w.gate));
    return y + linear(gate * linear(z, w.up), w.down);
}
```

Q, K and V read the same normalized input. A schedule may fuse their
projections or run them independently once the compiler establishes their
effects. Attention must see the new keys and values. Publish the new cache
length only after all layers succeed. Preserve the previous state on failure.

For a smaller example, this rank-one update ran through CFabric on Linux ARM64.
The arrays share one domain and the destination has independent storage.

```chapel
proc addRankOne(const ref x: [?D] real(32), const ref a: [D] real(32),
                const ref b: [D] real(32), ref y: [D] real(32)) {
    const s = + reduce (a * x);
    y += b * s;
}
```

A disposable test matched an independent reference at lengths 0, 1, 7, 31,
257 and 4,097 using exactly representable inputs. This covers the update only.
[Training](PLAN.md#fine-tuning) also needs gradients, optimizer state and restart tests.

## Target-dependent parallelism

A model calls `linear(x, w)`. The operation defines which elements depend on
one another. The kernel and its schedule define which units of hardware
cooperate, where data lives and when it is safe to reuse. The right schedule
can change **on the same GPU** between processing a long prompt and generating
one token.

Consider a dense projection X[M,K] times W[K,N] into a disjoint Y[M,N].
Each output has one writer. Each writer combines K products. This is the
portable Chapel definition for zero-based arrays. A 2 × 7 × 5 fixture with
X filled with 2 and W filled with 3 returned 42 at `y[1, 4]` on CFabric
`0aa5108d`.

```chapel
const outputs = {0..<M, 0..<N};
forall (m, n) in outputs {
    y[m, n] = + reduce [k in 0..<K] (x[m, k] * w[k, n]);
}
```

These are candidate schedules to measure. A fixed tile size in the model
would rule out useful choices.

| Target and workload | How to divide the work | What to check |
|---|---|---|
| CPU, single-token decode (`M=1`) | Split N into contiguous column tiles. Broadcast one input value across SIMD lanes and update several output columns together. | Splitting M alone would leave only one row of work. Check packing, vector width and the last partial tile. |
| CPU, prompt prefill | Assign rectangles of M and N to a persistent pool. Block K for cache reuse. | Check cache traffic, independent writes and the worker budget. |
| GPU, single-token decode | Let a thread group cooperate on one or more outputs. A packed layout may favor distributing K across lanes and reducing partial sums. | Check contiguous reads in the chosen layout, subgroup width and permission to change reduction order. |
| GPU, prompt prefill | Give each workgroup an output tile. Stage input tiles, accumulate in registers and use matrix instructions where legal. | Check shared storage, collective participation, accumulator type, synchronization and edge masks. |

On one Thor CPU core the [three-language comparison](cfab/bench/README.md#shared-vector-lowering-on-thor)
measured 1,831.59 µs for the direct Chapel projection at 1 × 1,024 × 1,024.
Walking adjacent columns took 420.88 µs before shared vectorization and
120.05 µs afterwards. C and Fab reached 120.93 and 119.75 µs with the same
indexed schedule. The benchmark uses raw pointers. The checked array form
above gives the compiler a separate scheduling problem.

Chapel's [`forall` semantics](https://chapel-lang.org/docs/language/spec/data-parallelism.html)
allow serial execution and require completion before continuing. A
[`coforall`](https://chapel-lang.org/docs/language/spec/task-parallelism-and-synchronization.html)
creates a task per iteration. Its tasks can depend on one another. Preserve
that distinction when lowering either loop. An explicit device placement or
barrier in a specialized implementation also has semantics the compiler must
honor. A host task join cannot retire an outstanding device operation.

## Specialized kernels

1. **Start with one portable implementation.** Preserve domains, strides,
   input and output access, reduction type and permitted evaluation orders
   until scheduling. Use an ordered loop or a specified tree when the
   reference requires a fixed sum order. Keep the [numerical contract](safety.md#numerical-contracts)
   identical across implementations.
2. **Generate variants for ordinary schedule changes.** Specialize tile
   dimensions with Chapel `param` values. Compare scalar, vectorized and
   pooled loops. Keep vendor instruction selection in CFabric. If the
   compiler misses a legal optimization, retain the portable implementation.
3. **Write a separate Chapel kernel when cooperation changes.** Packed
   dequantization fused into a projection, workgroup barriers and asynchronous
   staging can require explicit code. Isolate intrinsics in libraries. Test
   [upstream GPU features](https://chapel-lang.org/docs/technotes/gpu.html)
   independently in CFabric. Qualify NVIDIA, AMD and Apple GPU paths separately.
4. **Select among legal variants.** At load time filter by device capabilities,
   layout, precision, memory budget and build mode. At batch time check shape,
   alignment and tails. A variant requiring K divisible by 32 cannot handle
   K=33. Choose an eligible tail kernel or report an unsupported configuration.
   Never change placement or relax precision without authorization.
5. **Explain and measure each choice.** Extend `--explain-parallel` to report
   selected tiles, worker or block counts, vector width, reduction strategy,
   guards, copies and rejected candidates. Measure allocations, transfers,
   latency and throughput for decode and prefill separately. Tune offline.

## Implementation order

| Step | Evidence required |
|---|---|
| Checked array interop | Borrow read-only and mutable views from the C runtime. Handle nonzero origins, rank, strides, empty extents, bounds and recoverable errors. |
| Scalar and vector operators | Run ReLU, dot, RMSNorm and projection against C. Compare identical schedules first, then the best legal schedule for each. Use the [Fab experiments](cfab/bench/README.md) as additional baselines. |
| Decoder | Verify each layer, causal masks, grouped heads, cached single-token decode, chunked prefill and rollback. |
| Packed and device kernels | Exercise an odd final quantization group without expanding dense weights. Verify real device dispatch, copies, completion and [platform coverage](PLAN.md#hardware-and-kernel-roadmap). |
| Training | Compare adapter gradients against finite differences and reproduce the resumed optimizer state. |

## Current evidence

The [ReLU command](testing.md#chapel-and-numerical-references) reported four active
workers and zero mismatches across 1,048,579 elements on Linux ARM64.
The [Qwen4 kernels](../src/kernels/qwen4.chpl) and [TinyStories decoder](../src/models/stories.chpl)
exercise C pointer interop in real code. The projection benchmark separately
isolates the effect of loop order and SIMD. GPU execution remains a separate
qualification step.

The sibling CFabric checkout documents its current subset in
`docs/chapel.md`. This includes strided read-only array exports, zero-copy
slices, constrained generics, parameter specialization and CUDA placement.
CFLLM uses pointer exports for its existing C callers. Internal procedures
can specialize without changing the host ABI.

## Measuring CPU kernels

Run `make check` for correctness, then `make bench-chapel` for warm CPU
timings. The [benchmark](../tests/bench-chapel.c) reports median
microseconds per call across seven samples of 250 iterations. Input
generation, scratch resets and warmup are outside the timed interval.

| Kernel | Inputs |
|---|---|
| RMSNorm | 2,048 FP32 activations with FP32 or packed BF16 weights |
| Qwen3 attention and gradient | 257 visible tokens, one head of width 128, KV stride 1,024 |
| DeltaNet | One recurrent 128 × 128 head |
| LoRA projection and gradients | 2,048 inputs, 4,096 outputs, ranks 4, 8 and 16 |

The [LoRA kernels](../src/train/lora.chpl) specialize ranks 4, 8, 16, 24
and 32. The backward pass visits each row of B once, updating its gradient
and accumulating the rank derivatives in stack arrays. Other ranks keep
the general loop. Run the same benchmark binary on the same core when
checking timing variation. Measure end-to-end generation separately
with `make bench-stories` and a local TinyStories checkpoint.

### Qwen3 CPU input gradients

The [Qwen3 Chapel kernels](../src/models/qwen3.chpl) accumulate four
successive weight rows in each pass over the gradient. This keeps the
FP32 destination in a vector across the four additions. The CPU decoder
handles a short final group one row at a time. Rebuild the sibling
CFabric compiler with commit `674ba3eb4` or later for SIMD lowering.

On Thor, one worker computing a 32-position input gradient for a
4,096 × 4,096 NVFP4 matrix took 64.09 ms with single-row updates and
46.92 ms with four-row updates. These are medians of three trials,
each averaging three calls after warmup. The decoder tests compare the
result byte for byte with single-row accumulation, including odd row
counts, nonzero starting gradients and a scalar tail.

## Optional CUDA projection tuning

The [GPT-OSS projections](../src/kernels/gpt_vocab.chpl) share
[GptWeights](../src/kernels/GptWeights.chpl). Its constrained inline
conversion keeps BF16 weights packed until the dot product and rejects
incompatible storage formats during compilation.

On Linux with CUDA, run `make check-chapel-tune` to verify the two projection
shapes and replay their profiles. The test uses a small 257-row sample.
It checks each candidate against CFabric's CPU reference and compares
the replayed PTX byte for byte. It leaves the production kernels alone.

The CFabric-specific `@cfabric.tune` annotation compares runtime and fixed
2,880-column reductions for the vocabulary projection. Regular builds use
the runtime width and never benchmark the GPU. To tune for the full GPT-OSS
vocabulary on the deployment GPU, use the actual row count and BF16 storage.

```sh
mkdir -p build
../cfabric/cfabric --gpu=cuda --gpu-auto-loop --gpu-tune --gpu-schedule=warp \
  --gpu-rows=201088 --gpu-cols=2880 -sweightFormat=BF16 \
  --gpu-profile-out=build/vocab.json -o build/vocab.ptx src/kernels/gpt_vocab.chpl
../cfabric/cfabric --gpu=cuda --gpu-auto-loop --gpu-profile=build/vocab.json \
  -o build/vocab-replay.ptx src/kernels/gpt_vocab.chpl
```

This measurement requires about 1.08 GiB for weights alone. Use the
reported launch geometry and the profiled dimensions. The batched
projection takes `--gpu-batch=N` and uses thread scheduling. See
[the tuning test](../tests/chapel-tune.sh) for both commands.

## Tuning Qwen4 packed tensor cores

On the target CUDA host, use `make tune-qwen4 check-qwen4-tuned`.
This optional target requires `jq` and CFabric's version 9 packed
BF16 profiles. It builds `build/cfllm-tuned` separately. The regular
`make` and `cfllm` paths never run the tuner or load these profiles.

The [search](../tools/tune-qwen4.sh) checks batches 1 through 8 for
the 8192 × 256 mixer, the 8192 × 2048 QKV projection, the 4096 × 2048 Z
projection and their joined 12288 × 2048 projection. Each candidate
uses the production packed weights and inline argument layout with
synthetic inputs. CFabric checks every result against its CPU reference.
The build verifies offline PTX replay, then embeds the selected thread
counts and load variants. JSON profiles stay in `build/qwen4-profiles/`.

Before publishing the profile, [the mixer trial](../tools/tune-mixer.c)
compares the tuned 8192 × 256 projection plus its four-stream reduction
with the fused packed mixer. The two paths must write byte-identical
outputs for each batch width. The trial alternates launch order for ten
pairs of 16 iterations. It selects two grids only if they finish at least
5% faster in eight or more pairs. Otherwise the profile retains the
one-grid mixer, avoiding an extra launch and 8192 temporary FP32 values
per token. This final comparison reruns on each explicit tuning build.

Run the target on an idle GPU. Use `TILE_REPEATS=16` to increase the
default eight launches per trial. CFabric caches measurements by device,
driver, shape, repetition count and generated PTX. The tuned binary falls
back to the default kernel on device or driver mismatch. For an A/B
comparison with identical packed BF16 inputs, set
`CFLLM_DISABLE_TILE_PROFILE=1` for the baseline process. The tensor-core
option still controls whether the model rounds inputs to BF16.

```sh
CFLLM_DISABLE_TILE_PROFILE=1 build/cfllm-tuned --cuda --dflash -n 48 run etc/qwen4-exuo.toml 'def fibonacci(n):'
build/cfllm-tuned --cuda --dflash -n 48 run etc/qwen4-exuo.toml 'def fibonacci(n):'
```

## Optional Qwen4 CUDA routing

Set `CFLLM_CUDA_ROUTE=1` for Qwen4 CUDA inference to select experts and
normalize their weights on the GPU. This switch works independently of
tile tuning. It requires CFabric's `cf_cuda_route.h` and SM 80 or newer.
The default uses the host router. MTP and diagnostic calls use their
existing path.

After residual normalization and mixing, the worker projects the router,
shared gate and two shared inputs together. The warp router keeps weights
and the sigmoid gate on device. The [Chapel SwiGLU](../src/kernels/qwen4.chpl)
kernel consumes the shared inputs in place. Only the selected expert IDs
and widths return to the host for binding checkpoint views. Repeated IDs
share a gate, up and down view across up to four verification rows.

`make check-qwen4-router` checks 1–8 rows, pruned and full routers, ties,
adaptive widths and shared activations. GPU exponentials and FP32 softmax
can change scores, decisions near a mass cutoff and generated text.
Use `--no-expert-mass` to always retain eight experts. This still uses the
GPU's floating-point operations.

Run `make check-qwen4-tuned-model` with Qwen4 Exuo installed. Override
`QWEN4_TARGET` to point at another target checkpoint directory. The test
feeds fixed token sequences at widths 1 through 8 with all eight experts,
requires the device profile to match, and checks every vocabulary logit
against a process using the standard kernels. Tile tuning must preserve
the exact bytes. A third process enables GPU routing and reports top-token
agreement, maximum absolute error and RMS error. Those numbers describe
this input only. The test removes the temporary reference on exit.

### Repeat the full request comparison

Run `tools/bench-qwen4-tuned.sh` after `make tune-qwen4`. It rotates three
configurations of the same executable through three rounds. Each fresh
process completes the same four-token prompt with 48 output tokens,
DFlash, a 1024-token context and all eight experts. The output rate
includes prompt processing. It excludes process startup and loading.
The script checks profile selection and compares the generated bytes.
It fails if projection tuning changes the text, and reports differences
from GPU routing separately.

On a shared NVIDIA Thor with CUDA driver API 13000, CFabric `464249bde`
and CFLLM `e45d694`, the nine completions matched. The tuning build used
`TILE_REPEATS=3` and selected the fused mixer at all eight widths.

| Round | Default output tok/s | Tuned output tok/s | Tuned with GPU routing tok/s |
| --- | ---: | ---: | ---: |
| 1 | 4.46 | 7.41 | 6.98 |
| 2 | 3.68 | 7.90 | 7.45 |
| 3 | 8.69 | 17.26 | 6.84 |

The GPU was busy with other work and timings varied widely. These samples
do not establish a speedup. Repeat on an idle GPU before choosing a
deployment configuration. In the separate fixed-token test, all 1,141,936
tuned logits matched the default bit for bit. GPU routing preserved the
eight top tokens with a maximum absolute logit difference of 0.7112
and RMS difference of 0.07785.

## Qwen4 value cache

The [Chapel value scan](../src/kernels/qwen4.chpl) takes the logits, their
peak and a pointer to one of two KV heads. It reads a contiguous 256-float
head at a time and reuses one softmax weight across its 256 components.
The 1 KiB running sum occupies the destination. The first token initializes
it. A single token with unit weight needs only the gate. The original loop
visited one component at a time with a 2 KiB stride and reread the entire
score array for each component.

Reproduce the [paired timings](attention-thor.csv) on Linux with a free CPU
core. The reference column loop and the row loop both use CFabric. Run
from the repository root.

```sh
make kernels
../cfabric/cfabric --link -o build/bench-memory tests/bench-memory.c build/qwen4.o
taskset -c 6 build/bench-memory
```

| Tokens | Column scan, µs | Row scan, µs |
|---:|---:|---:|
| 1 | 2.46 | 2.37 |
| 17 | 3.46 | 2.93 |
| 257 | 59.01 | 13.88 |
| 512 | 124.94 | 26.00 |

These are medians for one head on Jetson AGX Thor, Linux ARM64, CFabric
`d71df207`, with variable clocks. Each length uses one warmup pair and
nine alternating timed pairs with resident inputs. Both include softmax
weights, accumulation and gating. Logit computation, score restoration,
projection, model loading and device transfers are outside the timer.
[Kernel tests](../tests/kernels.c) check both heads against a double
precision reference. SIMD can contract a multiply and add. Separate energy
reductions let CFabric reuse each input vector for both operands.
