# Fab for inference

Start with the [decoder](../../cfab/examples/decoder.fab). Then read the [portable definition and two kernels for linear](../../cfab/examples/linear.fab) and [depthwise convolution](../../cfab/examples/depthwise.fab).

**Experimental design, version 0.1.** This proposal refines the original [CFLLM rationale](cfllm.md) and [Fab syntax notes](fablang.md). The [current roadmap](../PLAN.md#language-choices) targets Chapel for models and kernels. The files in [cfab/examples](../../cfab/examples/) illustrate proposed Fab syntax. Run `python3 cfab/tests/reference.py -v` from the repository root for executable mathematical checks. See [implementation status](IMPLEMENTATION.md) for the subset supported by the sibling CFabric compiler and [CPU benchmarks](bench/README.md) for measurements.

The [Chapel pilot](../PLAN.md#chapel-pilot-and-remaining-gaps) comes before general Fab task syntax. These examples describe the model and kernel contracts to test across both languages. CFabric should reuse one scheduler for equivalent operations.

## The decision that keeps the source small

Give each operation **one meaning and multiple implementations**. A model calls a typed operation. An ordinary Fab expression defines its result, shapes, state changes and numerical requirements. A kernel says `implements linear` and supplies a faster implementation for a subset of inputs. A build binds the two. The model never names the kernel, even indirectly through an untyped callback.

For example, the same source line

```fab
q = rope(split_last(h @ wq, H, R), pos)
```

can read a packed column while computing a single-token dot product, use a blocked matrix multiply for a prompt, or participate in a compiled graph with the K and V projections. Splitting the last axis changes logical indexing. It does not force a temporary. Keep the three projections separate in source so optimizers can combine them where useful and keep different encodings where needed.

Four decisions have different owners.

| Question | Authority | Forbidden shortcut |
|---|---|---|
| What result and state are observable? | Model and portable `op` definitions | A backend changing padding, scaling or position conventions |
| Which algorithms are legal? | Op contract and numerical profile | Inferring fast math from a target name |
| How does this implementation execute? | Kernel, library binding or graph compiler | A model branching on hardware |
| Which implementation ships and when does it run? | Versioned deployment plan | Unreported copies, tuning at first request or silent CPU fallback |

`op` is a reusable model-mode function with a public contract. It adds no third execution mode. Keep CFLLM's host in its preferred systems languages. Share typed operations and effects through CFabric. Defer training, general-purpose concurrency syntax and optimizer metaprogramming until inference works.

## 1. Minimal semantic core

Use indentation, immutable bindings, ordinary calls and one half-open range spelling, `lo ..< hi`. A continuation after a closing parameter list can begin with an indented `->`. A kernel may rebind a local accumulator into successive SSA values. Only `mut`, `out` and moved resources authorize external writes.

| Source | Meaning after elaboration |
|---|---|
| `Tensor[f32, [T,D]]` | Logical element type and ordered extents. Layout and address space arrive later. |
| `tensor[t in T, d in D]: yield e` | Independent output at each coordinate of the Cartesian product. `in T` abbreviates `in 0 ..< T` for an extent. |
| `sum(k in K, e)` | Map and fold from typed zero. Multiple indices iterate lexicographically in reference order. |
| `a @ b` | Contract the last axis of a with the penultimate of b. Broadcast leading batches. Rank two lowers to `linear` for supported weights. Use `dot` for vectors. |
| `a * b`, `a + b` | Elementwise, align trailing axes, permit equal extents or singleton expansion. No implicit outer product. |
| `x[:,newaxis,:]` | Insert a singleton logical axis. Broadcast reads may share storage. Writes through expanded axes are forbidden. |
| `split_last(x,H,R)` | Output at [...,h,r] reads input [...,h*R+r]. Require last extent H*R. `merge_last` is the inverse. |
| `get(x, indices, outside=0)` | Select zero for an invalid index without issuing the invalid load. Ordinary indexing requires proof of validity. |
| `parallel for` | Unordered independent iterations with a join at the region boundary. Require disjoint writes and no cross-iteration read/write conflict. |
| `blocks([M,N],[BM,BN])` | Origins (i*BM,j*BN) inside the output. Positive steps. Last blocks may be partial. |

A dimension variable unifies across a signature. Model parameters such as D and H and tuning parameters BM, BN, BK are build constants. Call dimensions such as T and P can remain runtime values. Specify which dimensions to specialize in the build. Never generate one binary per sequence length by default. Allow zero extents. Require positive head counts and widths, check divisors before division, and use signed mathematical index expressions so `y-1` at zero is meaningful.

Use interval and affine proofs, constant products and explicit divisibility constraints. If proof fails, generate a checked dispatch guard where possible or require an explicit boundary operation. Validate shape products, byte spans, alignment, offsets, alias ranges and capacity before launching. Narrow indices to 32 bits only when all intermediate offsets fit. Otherwise use wide arithmetic or split into proven windows. Ownership proofs disappear. Dynamic validation and tail masks stay where required. This amends the blanket erasure rule in the notes.

**A shape match can still be wrong.** For [S,H,R], multiplying by [S,R,H] yields [S,H,H]. That mixes heads within a token. The decoder's indexed definition produces [T,H,S], normalizes over keys S and maps each query head to its KV group. A test with one visible token and distinct values per group catches the mistake even when all extents coincide.

## 2. What the inference engine needs

Keep the compiler's primitive set smaller than the model library. Every library operation has a decomposition or a versioned external contract. Preserve recognized operations until backend selection so an implementation can replace a whole region.

| Primitive family | Library uses | Rules that matter |
|---|---|---|
| Map, select, index, reshape, permute, concatenate | activations, RoPE, pixel shuffle, embeddings | Define axis order, boundary behavior and cast points |
| Contract, reduce, window | linear, grouped convolution, pooling, RMSNorm, softmax | Accumulator, identity, dilation, stride and padding |
| Gather, scatter, segment, prefix scan | ragged batches, sparse rows, MoE routing, sliding windows | Validate indices, reject colliding writes unless a combiner is given |
| Sort, select top k, counter-based random draws | routing and sampling | Break ties by lower original index, key draws by request, position and draw number |
| Conditional regions, bounded loops, state-carrying scan | recurrent nets, state-space models, decoding, early exit | Declare carried types, effects and a memory bound or explicit growth path |
| Linear resources and ordered effects | KV append, rollback, recurrent state, output streams | One successor per consumed handle, including on failure |
| Plan-level transfers, events and collectives | tensor, expert and pipeline parallelism | Specify mesh, sharding, collective order, precision and completion |

For example, [depthwise](../../cfab/examples/depthwise.fab) needs only indexing and a reduction. Lower to a direct stencil or a library convolution. Materializing an im2col buffer is a candidate with a workspace cost. For MoE, select experts, count assignments, prefix-sum offsets, gather by expert, apply grouped linear, then reduce weighted outputs by token. Preserve the routing order in deterministic mode. A bounded workspace must handle the case where every token picks the same expert.

### State is explicit even in model mode

`KV[P,C,G,R]` owns two logical [P,G,R] sequences with capacity C. Reading borrows. `append` consumes the previous version and returns its successor. A moved name cannot be read again. The runtime can write in place if storage is exclusive. A shared prefix requires reserved private space for a changed tail page. A failed reservation returns the original state unchanged. Validate and reserve across layers before publishing any new length. Speculative decoding publishes only the accepted prefix and discards unaccepted writes.

In the example, positions are absolute, zero-based and contiguous. RoPE rotates adjacent pairs by position times 10000^(-2i/R) for pair i. RMSNorm multiplies by its weight after dividing by sqrt(mean(x²)+eps) on the last axis. SiLU(x) = x*sigmoid(x). Alternative conventions are explicit parameters. The cache stores rotated keys and unrotated values. A windowed cache must track absolute position separately from retained length.

Batch requests using flat token storage and validated monotone offsets starting at zero and ending at the token count. Apply the same decoder independently to each segment and its own state. Page tables, prefetch and scatter destinations belong to the implementation. A zero-length chunk leaves state unchanged. No request may observe another request's keys.

### Numerical contracts

Define results against a reference, then specify permitted transformations separately from acceptance tests.

* **Reference** uses source order, explicit rounding at typed boundaries, separate multiply and add, and specified math routines. Pin routine versions for bitwise tests. Reject a strict build if a required behavior is unavailable.
* **Deterministic** fixes reduction trees, math implementation and random stream for a recorded target and plan. Repeated runs there must agree bitwise. Cross-target checks use the declared tolerance.
* **Throughput** permits named changes such as FMA, reassociation or approximate exponentials when enabled for that operation. Lower precision inputs, denormal flushing and weight quantization each require separate permission.

Default neural reductions and products on f16/bf16 inputs accumulate in f32, with explicit result conversion. Kernel arithmetic requires matching types or explicit casts. The decoder uses f32 throughout for clarity. A mixed-precision variant must specify where rounding occurs. Preserve those boundaries across fusion.

For finite results test `abs(actual-ref) <= atol + rtol*abs(ref)` per output with thresholds set before tuning. Check integer outputs, masks, shape, state lengths and routing indices exactly under the same inputs. Define NaN, infinity and signed-zero behavior per profile. For masked softmax, exclude invalid elements before max and sum, return zeros for an empty row, propagate active NaNs, split mass equally among positive infinities and return zero for all negative infinities. Fast finite-only variants require a valid input contract covering intermediate scores. Also test end-to-end logits and task quality. A kernel tolerance alone cannot bound errors through repeated decoding.

### Quantization is part of the input contract

Separate the logical arithmetic from the stored encoding. In [linear](../../cfab/examples/linear.fab), `read` is identity for f32. For the illustrative `s4g32` encoding, store each output column separately, two signed two's-complement nibbles per byte, even k low, unused high nibble zero. Each column has ceil(K/32) finite f32 scales. Decode as `f32(sign_extend(nibble))*scale[k//32]`. At K=33 a column uses 17 data bytes and two scales. This is a new example format, distinct from GGUF Q4_K.

A format descriptor also records version, grouping axis, scale dtype, zero point or codebook, byte order, packing order and tail policy. Repacking is legal if decoded values are preserved. Requantizing requires a new artifact and a separate quality evaluation. Compare a packed kernel against decoded weights first, then compare the quantized model against the original. Prefer decoding inside the consuming dot product when it wins. Charge all prepacking time and resident memory to the plan.

## 3. How to get fast binaries

Optimize for a named workload on a named device. A low-latency decoder, a prompt processor and a throughput server can legitimately ship different binaries from the same model.

### A worked choice

Consider one [M,4096] by [4096,4096] projection. With s4g32 the weights alone occupy 8 MiB of codes and 2 MiB of scales. At M=1 the useful work is 33,554,432 operations counting a multiply-add as two, or 3.2 operations per weight byte if read once. At M=128 perfect reuse raises that ratio to 409.6. These are bounds on reuse, excluding activation traffic, unpacking and padding. They explain why the compiler should try different algorithms.

| Runtime case | Candidates to measure | Common loss to inspect |
|---|---|---|
| One token, packed weights | Vectorize along K, partition columns across workers, fuse decode and dot, try split K with explicit partial reduction | Reading a full dequantized matrix, idle cores, reduction overhead |
| Small continuous batch | Reuse a decoded weight block across rows, grouped GEMV, narrow GEMM | Padding to a large block or waiting to fill a batch |
| Long prompt | Blocked GEMM, native matrix path, vendor library, fused epilogue | Register spills, repeated packing, unnecessary writes |
| Long-context attention | Stream pages, share KV across grouped heads, split long histories and merge partial reductions | Score materialization, scattered reads, excess synchronization |

For finite attention scores use the following alternative to the dense definition. For each query keep running maximum m, mass l and unnormalized vector u. Initialize with an empty state. Skip blocks with no valid keys. For a nonempty block of scores s and values V:

```text
next  = max(m, max(s))
alpha = 0 if empty else exp(m - next)
p     = exp(s - next)
u     = alpha*u + p @ V
l     = alpha*l + sum(p)
m     = next
empty = false
```

Return zero if empty, else u/l. Here p is a row vector. Rescaling converts both old sums to the new maximum. Two nonempty partial states merge by rescaling each to their common maximum and adding both numerators and masses. This permits parallel decode across KV pages. It changes floating-point order, so register it only for profiles that allow that change. Scratch per query can be proportional to R plus the block width instead of the full history. The [reference checks](../../cfab/tests/reference.py) compare this recurrence with dense evaluation.

### One shared IR, multiple exits

1. **Typed tensor SSA** carries op identity, symbolic extents, logical index maps, encoding, precision, effects and source spans. For example, `append(%kv0,%k,%v) -> %kv1` consumes a resource. `attention(%q,borrow %kv1,%pos) -> %a` depends on that version. A rewrite cannot move it above the append unless it supplies the same visible keys and preserves the state update.
2. **Region selection** keeps competing decompositions, fused kernels, vendor calls and graph partitions. Include layout conversions, transfers, workspace, scratch lifetime and synchronization in the comparison. A graph backend may consume a whole region here. Require explicit plan edges at each boundary.
3. **Schedule** binds independent coordinates to workers, block sizes, vector axis, reduction tree, layouts, prefetch distance, staging depth and tails. A candidate is legal only under its shape, stride, alignment, alias, precision, capability and resource predicates. A hand-written kernel enters here with its own constraints.
4. **Target kernel IR** encodes work ownership, issuing participants, memory spaces, lane distribution, instruction atoms and completion dependencies. Preserve a single vocabulary with typed extensions. Lower to native code or a device toolchain. A descriptor can select an existing emitter. A new instruction protocol may also require new lowering and verification code.
5. **Executable plan** binds buffers to arenas, schedules transfers and collectives, links artifacts, and installs an ordered dispatch table. Reuse storage only after the last asynchronous consumer completes. The host supplies persistent, scratch and output storage. Reject a plan over budget before execution.

A fused QKV projection is legal when all three use the same normalized input and compatible arithmetic. It may keep three output views. A cache append must remain visible exactly once. If a fused expression changes a required rounding point, duplicates an append or increases peak memory past the limit, reject it. Retain source-to-instruction mapping and a build option to disable fusion for a named region.

### Kernel rules

In [blocked](../../cfab/examples/linear.fab), each workgroup owns a disjoint output rectangle. Each `stage` cooperatively copies a padded block. The first barrier makes all writes visible, the second prevents early reuse while others read. `mma` here is a synchronous logical matrix update under the selected numerical profile. `store_valid` writes only in-range elements. K=0 stores zero. A zero output extent launches no work. All lanes participate in barriers even on edges. No branch on a varying predicate may bypass a required collective.

Keep the kernel library small. Provide load/store with masks, lane exchange, reductions, atomic operations with memory order and scope, stage, barrier, matrix update and explicit async issue/wait. A pinned atom or memory space is a hard constraint. A generic matrix update can use scalar or vector instructions with a reported lowering. An asynchronous operation returns a linear completion token. Destination reads and source reuse require completion and any necessary visibility synchronization. A barrier alone does not consume an unrelated completion token.

Separate **who owns the result**, **who issues an instruction** and **who must rendezvous**. A single `exec one` cannot answer all three. For example, a workgroup may own an output block while one elected lane initiates a matrix operation. No model needs to know which.

### Target descriptions and coverage

A versioned capability record contains device and ABI features, supported storage/arithmetic triples, vector widths or scalable lengths, legal atom shapes, layouts, issuer and participant scopes, accumulator classes, memory limits, copy and completion protocols. Keep measured costs separate. Query actual device, OS and toolchain capabilities. Treat the fixed occupancy figures and speedups in the original notes as hypotheses until measured.

| Target family | Candidate implementation path | What the compiler must handle |
|---|---|---|
| x86-64, Arm64, RISC-V, small CPUs | Scalar baseline, fixed or scalable vectors, matrix extensions, tuned BLAS | Feature and OS guards, vector tails, cache blocking, thread count, NUMA placement |
| NVIDIA GPUs | Native kernels and library calls, optional asynchronous matrix instructions | Distinguish elected issuer, CTA ownership and completion per [PTX ISA](https://docs.nvidia.com/cuda/pdf/ptx_isa_9.2.pdf) |
| AMD GPUs | HIP kernels, wave operations, library calls | Bind wave width and fragment layout per architecture using [rocWMMA capabilities](https://rocm.docs.amd.com/projects/rocWMMA/en/docs-7.14.0/api-reference/api-reference-guide.html) |
| Apple GPUs | Metal compute, SIMD-group and MPP candidates | Query supported operations and scopes per [Metal Performance Primitives](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf) |
| Intel and other desktop, mobile or browser GPUs | Native libraries, subgroup kernels or portable compute shaders | Check subgroup, precision, workgroup and binding limits. Keep a plain compute variant |
| NPUs, TPUs, DSPs, graph-only devices | Export supported subgraphs to an SDK, for example via [StableHLO](https://openxla.org/stablehlo/spec) where accepted | Negotiate dynamic shapes, state, supported operators, copies and fallback boundaries |

These are design targets. Support requires an actual emitter or SDK adapter, correctness tests on the device and published performance data. A graph-only device may expose no programmable kernel interface. Report opaque regions explicitly. A portable host implementation remains available in a mixed deployment only if authorized by its plan. A device-only build fails with a list of unsupported regions.

### Shipping and measuring

Build ahead of time. Ship one specialized artifact per target or a bundle with a small feature selector. Dispatch once at session setup for fixed properties, then by guarded workload class at request boundaries. For example, a packed M=1 specialization requiring K divisible by 32 must lose to a tail-capable candidate at K=33. Prove coverage with a final general variant or reject uncovered inputs. Keep cold variants out of the hot instruction path.

Use a separate deployment file. This illustrative profile is a starting point for measurement.

```toml
[build]
mode = "aot"
math = "deterministic"
tuning = "offline"
allow_host_fallback = false
scratch_mib = 256

[workload]
objective = "minimize_p95_inter_token_latency"
batch = [1, 4, 16]
prompt = [1, 127, 128, 129, 2048]
context = [128, 4096, 32768]
generated_tokens = 128
```

Tune offline against real request distributions. Discard illegal or inaccurate candidates first. Use a held-out workload to choose among survivors. Cache the selected schedule, guard order and generated artifact digest with a key covering normalized IR, model/encoding and packing versions, shape and stride class, precision, memory limits, topology, hardware features, compiler, driver, SDK, library versions and objective. Invalidate on a changed legality dependency. Retune when the workload or measured costs change. Pin tools and nondeterministic build inputs for byte-level reproduction. A schedule alone cannot guarantee identical binaries.

For every dispatch path report the selected implementation, predicates, rejected alternatives, fused source lines, copies, workspace, launches, synchronization, vector width, atom, register usage and spills where available. Distinguish estimates from measured counters. Example diagnostic:

```text
linear  M=1 K=4097 N=4096  s4g32
  packed_aligned rejected   K % 32 = 1
  packed_tail selected      128 full groups + 1 valid weight
  full weight temporary     0 bytes
```

Compare against the best available tuned library and a hand-written implementation using identical inputs, precision, thread counts, memory limits and timing boundaries. Record cold load and packing separately. Warm up, synchronize device completion, interleave trials and report distributions and uncertainty. Measure kernel time and effective bandwidth alongside time to first token, p50/p95/p99 inter-token latency, prompt and generated tokens/s, peak memory and binary size. Record power mode and throttling. A microbenchmark win can lose after a layout conversion. Release decisions use end-to-end results.

## 4. First implementation sequence

1. Implement tensor types, indexed expressions, reduction, constraints and a reference evaluator. Accept the three example files and reject model access to hardware symbols, mismatched contracted dimensions and use after move.
2. Lower linear to scalar and vector CPU code. Test noncontiguous views, zero extents, odd grouping, unaligned buffers and overlapping output rejection. Inspect assembly for vectorization, tails and accidental temporaries. Compare against a tuned CPU baseline.
3. Run the decoder with explicit KV state. Compare prefill, chunked and incremental execution, including nonzero positions, page boundaries, shared prefixes, rollback, ragged isolation and exhausted capacity. Add a second architecture using depthwise convolution or recurrent scan.
4. Implement one GPU backend and a dissimilar second backend with the same model and operation definitions. Reject divergent barriers, missing waits, unsupported pinned atoms and incomplete stores. Then try a graph-only adapter to test partitioning.
5. Publish per-device correctness, latency and throughput results with replayable plans. Promote only measured configurations. Keep a regression case for each failed optimization.

The current Python tests use high-precision host arithmetic for selected attention and packed-dot semantics. They do not execute Fab, RoPE, the whole decoder or any target kernel. The first compiler milestone is to run those same checks on generated code.

## Earlier model and projection sketches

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
