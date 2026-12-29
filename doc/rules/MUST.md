# MUST — CFLLM engineering rules

Start with the [operation contract](#define-the-operation-first).
Apply the checks for the path you change, review [mistakes to avoid](DONT.md)
and [verify the result](#verify-and-commit). Look up [earlier experiments](XP.md)
before repeating a tradeoff.

| If changing | Check |
|---|---|
| Kernel or compiler | [Dependencies](#measure-dependencies-and-waits), [projection layouts](#compare-projection-layouts), [memory traffic](#budget-memory-traffic) and [reuse](#keep-optimization-reusable) |
| Device placement | [Next consumer](#choose-the-accelerator-for-the-next-consumer), [bindings](#reuse-gpu-buffer-bindings) and [CPU fallback](#keep-gpu-execution-optional) |
| Cache or decoding | [Ownership](#protect-storage-and-state), [chat context](#budget-the-full-chat-context), [shared KV](#share-keys-and-values-across-query-heads) and [committed output](#measure-speculative-decoding-by-committed-output) |

## Define the operation first

- Write down shapes, layout, stride units, alignment, storage and accumulator
  types, valid tails, aliasing and which buffers the operation can modify.
  Include the owner and lifetime of every borrowed view.
- Keep an independent scalar reference. Set the [numerical policy](../safety.md#numerical-contracts)
  before tuning. Specify rounding points, permitted FMA and reduction order,
  exceptional values and tolerances. Accumulate BF16 and FP16 in FP32 by
  default. Compare indices, masks, cache positions and lengths exactly.
- Preserve visible behavior across a refactor. Cover the existing behavior
  with a test first, including errors and cleanup. Isolate intentional API,
  layout or precision changes so callers and fixtures can migrate together.
- Keep all eight experts when the profile and CLI omit the routing budget.
  Profiles that enable adaptive routing must document the possible answer
  change and support `--no-expert-mass`. For target-only comparisons disable
  both speculation methods and match the expert policy on both sides.
  Specify the mass denominator, tie order, allowed widths and
  renormalization. Test thresholds on both sides and
  exactly at equality. Mix different widths in one tile and poison skipped
  expert pointers so an accidental read fails the test.
- Count repeated expert IDs within each layer and tile before sharing weight
  loads. Group only active slots that use the same matrices, scales and
  factors. Preserve each token's output slots and reduction order. Check
  singletons, partially filled groups, repeated full groups and the final
  slot against serial results. Report saved loads separately from elapsed time.

## Measure dependencies and waits

- Time a CPU-to-GPU change from the last common producer through the
  first common consumer. Include extra launches, host retries and any
  new waits. Compare the [PLE interval](XP.md#include-the-host-fallback-in-ple-timing)
  across both paths even when one has no intervening kernel.
- When a stream wait reports a launch failure, match the process and
  timestamp to the driver log before attributing it to a kernel. Keep
  failed captures separate and retest the same workload in a fresh process.
- Correlate a stream wait with submitted work on the same thread. Log
  the time still inside the API after the last grid finishes. If most
  of the wait overlaps execution, measure [the work between dependent
  launches](XP.md#queue-the-draft-filter-with-its-consumers) before
  adding graph capture or changing spin policy.
- Before joining packed projections, check the common input width, tile
  boundaries and offsets inside one live allocation. Trace the new output
  stride through every consumer and compare state after replay. Repeat
  [the throughput test](XP.md#measure-packed-projections-at-serving-concurrency)
  at serving concurrency with both launch orders.
- Size shared memory from the highest live index across all warps and
  helper calls. Include tails, reduction slots and padding. Check static
  bytes and spills in the assembled kernel, then measure one stream and
  concurrent streams separately. See the [Thor results](XP.md#size-block-scratch-from-the-kernel).
- Identify the producer, first dependent consumer and buffer lifetime
  before moving a fence. Measure normal wall time, device execution and
  CPU wait separately. Report the cost of instrumentation and validate
  its outputs against the uninstrumented path.
- Update the [parallelism audit](../parallelism.md) for new kernel entry
  points and run `python3 tests/check-parallelism.py`. Use accepted rows
  per unit time for speculative work and fresh visible answers for chat.

## Reuse GPU buffer bindings

- Separate fixed arguments from mutable offsets and replaceable buffers.
  Retain mapped views only while the mapping is live. Rebind KV after
  growth and reset offsets when switching between prefill and decode.
- Check the first write past the old capacity and compare a batched prompt
  followed by verification with serial execution. Time command encoding
  separately from GPU execution and [full decode](XP.md#prepare-fixed-metal-bindings-once).

## Share keys and values across query heads

- Keep each threadgroup inside one KV head. Preserve separate dot products,
  sinks, softmax peaks, masses and output channels for every query head.
- Measure short windows and long prefixes separately. Test the switch
  points on both sides, including four causal rows with distinct queries
  and a partial final chunk. Compare intermediate reductions before
  merging. See the [M1 Max measurements](XP.md#share-kv-loads-across-query-heads).

## Compare projection layouts

- Count the bytes per element of both operands. Compare sharing one input
  across output rows with sharing one weight row across tokens. Include
  the cost of restoring the layout expected by the consumer.
- Test each supported batch width with distinct inputs. Compare every
  logit in logical token and row order, then check tie breaking and
  continued decoding after a rejected draft. See the [Apple measurements](XP.md).
- Alternate benchmark order on the same device with the same mapped
  weights. Record warmup, sample count, spread and the unit of work.
  Keep a slower result in the experiment notes when it changes the choice.

## Budget memory traffic

1. Count input reads, output writes, temporary writes **and reads**, copies
   between devices and peak live scratch per worker or workgroup. Multiply
   by active workers, heads, layers and tokens as appropriate. Separate
   one-time setup from the cost of each decode step.
2. Read mapped weights in place when the layout permits. Validate and pack
   once per weight revision, format, layout and target when packing pays off.
   Keep reusable weights, KV pages and intermediates resident near the next
   consumer. Keep a bound on retained memory and account for eviction.
3. Walk the contiguous dimension in the inner loop. Reuse an input load for
   repeated operands, hoist invariant work and accumulate in registers.
   Size tiles for the live data in the target cache or workgroup memory.
   Partition writes to avoid cache line contention. Check for spills.
4. Fuse a producer with its consumer when it removes a pass and preserves
   precision, aliasing, synchronization and state updates. Compare the fused
   and separate paths at realistic widths and concurrency.

For example, widening an 8,192-element BF16 row into FP32 scratch costs
32 KiB of writes and 32 KiB of reads per output row, in addition to the
16 KiB weight input. Widening at the multiply can remove both scratch
passes. These are logical bytes. Use hardware counters to report DRAM traffic.

### Checks that caught real costs

| What to inspect | What to verify |
|---|---|
| Sum of squares | On ARM64, eight FP32 inputs take two 128-bit loads. Each FMA can reuse the same register twice. Inspect the inner loop and include a counterexample with different row offsets. |
| Attention | Keep one head's 1 KiB accumulator hot. Initialize it from the first value row and reuse each softmax weight across all 256 components. Time one token as well as a full context. |
| GPU reduction | Map adjacent lanes to adjacent weights. Use a whole warp for a shuffle reduction only if every required lane participates. Test undersized grids, short rows, odd widths and partial blocks on the fallback. |
| Kernel setup | Size argument and scratch storage from actual use. Check generated device code for per-thread copies of a host argument table and unused private arrays. |
| CUDA scratch | Keep the block scratch base fixed and express row offsets in the index. Check for `LDS` and `STS` in the assembled code. Test mixed pointer sources and benchmark each launch width with its [actual argument and weight loads](XP.md#verify-shared-addresses-in-the-assembled-kernel). |
| Address arithmetic | Hoist row bases and scale pointers. Inspect the assembled inner loop for repeated wide multiplies. Recheck spills and timings on both the large projection and the narrow injection matrix. |
| Recurrent tiles | Give each lane ownership of the same state elements across consecutive rows. Keep time ordered, write only the committed state, and test the rank-one replay against serial steps. |
| Compressed keys | Measure index scoring separately from top-k selection and attention. A longer history grows the scan even when the visible set is bounded. Verify tied group IDs, incomplete tails and launch overhead near each dispatch threshold. |
| Parallel reductions | Check every slice in the generated loop. Reuse shared read-only inputs across independent sums with equal bounds. Preserve dependencies, per-lane accumulation order and the fallback for partial warps. |

The [Thor attention measurements](../chapel.md#qwen4-value-cache) illustrate
why both ends matter. Streaming rows cut the median for 512 tokens from
124.94 to 26.00 µs per head. The first version slowed down a single token.
Handling a single unit weight directly brought that case to 2.37 µs against
2.46 µs for the column scan. Recheck these choices on each target.

### Follow the cost through a whole request

- Time tokenization, prompt processing, generation and output separately
  when choosing where to optimize. In byte-pair encoding a merge changes
  only its two neighbors. Cache unchanged candidates and preserve leftmost
  tie breaking. For small top K, measure bounded selection against sorting
  the entire vocabulary. Verify tied scores and seeded draws at the cutoff.
- Choose layout for the readers. The [Stories CPU loop](../../src/models/stories.chpl)
  visits contiguous value channels for one time step. The [CUDA warp](../../src/kernels/cuda/stories.c)
  reads adjacent time steps for one channel. Both append once per position.
  Include append cost and test a partly filled final tile.
- Measure model setup, driver initialization and JIT, the first request,
  and repeated requests in one process. Record clock scaling and compare
  the same prompt and output length. Use `make bench-stories` and
  `make bench-stories-cuda` for the decoder, then time the actual CLI or
  HTTP workload. Compare latency per request and total delivered tokens
  per second at fixed concurrency before choosing CPU, GPU or both.

## Choose the accelerator for the next consumer

- Use [background projections](XP.md#background-neural-engine-work) for
  independent work with an explicit input and output budget. Bound in-flight
  rows and respect backpressure. Match foreground answers with replay
  disabled or excluded. Report both completion rates, including work lost
  to contention. Validate a cached result against its model revision,
  precision and input before reuse.

- Run `python3.11 tools/bench-apple.py` from the repository root on Apple
  silicon with macOS 14.4+, Xcode, NumPy and coremltools. The optional
  probe compiles the same Chapel projection for ARM64 and Metal, and a
  matching Core ML layer for three device policies. It needs no checkpoint.
  Record the compute plan's preferred device separately from the allowed
  devices. Use a device trace for claims about actual placement.
- Time both a standalone call through completion and a chain of operations
  sharing one submission. If a producer and consumer are already on Metal,
  include the cost of breaking that chain, converting formats, waiting and
  resuming. Measure independent CPU work in parallel only when it has no
  dependency on the pending result.
- On the 32 GiB M1 Max, a 4096 × 2880 projection with exactly representable
  inputs took 785 µs on ARM64 and 290 µs on Metal in one run (31 samples
  after four warmups). Repeating the same weights 32 times per submission
  took 47 µs per projection. This measures warm reuse. Real layers stream
  different weights. Core ML with CPU and GPU enabled planned the CPU.
  With CPU and Neural Engine enabled it planned the Neural Engine, took
  768 µs and differed from the FP32 reference by up to 0.00048828125.
  Keep the Metal path for this shape. Retest before changing placement,
  especially for larger batches or lower precision.
- On this target use `make inspect-chapel` for ARM64 disassembly and Metal
  AIR. Check aligned vector loads, scalar tails and register conversions.
  Run `make check-chapel-reference` with upstream Chapel to compare outputs,
  then `make check-gpt-oss-metal check-gpt-oss-verify check-gpt-oss` with
  the GGUF. Report any unavailable device or fixture explicitly.

## Keep GPU execution optional

- Generate and embed device code with CFabric. Resolve the driver with
  `dlopen` and check each required symbol only when the user selects that
  backend. Verify CPU startup without a driver. On Linux inspect
  `readelf -d ./cfllm` for accidental vendor dependencies. Fail clearly if
  an explicitly requested device cannot run the model.
- Upload immutable weights once. Keep KV storage and a stream per active
  sequence. Check which pointers the device can access. A mapped host
  allocation can have a different device address. Require coherent host
  page tables only for paths that dereference ordinary host pointers.
- Queue dependent kernels on the same stream until the CPU needs a result.
  CFabric kernels read the argument array on device. Keep a distinct array
  for each outstanding launch. Validate the entire chain before changing
  state and drain submitted work even when a later launch fails. Check
  every supported row count. Measure the actual tail widths used by the
  draft and prompt. A split tail can reread a whole vocabulary matrix.
- When recycling request memory, bound the idle storage per worker and
  release variable-length buffers. Start a new sequence on the used
  allocation and compare it with a simultaneous fresh sequence before
  and after the first token. Include logits, history and live KV.
- Inspect [CPU objects, PTX and assembled GPU instructions](../attention-cuda-thor.md).
  Check address calculations, physical registers and spills. Label offline
  assembly separately from driver JIT results. Test the actual driver before
  adopting instructions that require a particular GPU architecture.
- When a greedy decoder can produce several IDs per launch, bound the
  chunk by the output budget and remaining context. Stop at EOS. Overlap
  the next chunk with CPU output and wait for its stream before reading
  results or reusing storage. Measure first-token latency as well as rate.
  Test disconnect followed by worker reuse, and limits just below, at and
  above one chunk. Run `make check-stories-cuda` on NVIDIA hardware.

## Keep optimization reusable

- Use [Chapel](../chapel.md) for portable math and kernel definitions. Keep
  storage, device calls, scheduling and service ownership in [C](../runtime.md).
  Isolate target intrinsics and any C fallback for unsupported Chapel features.
- Put reusable loop recognition, legality checks and transformations in the
  [shared CFabric lowering](../cfabric.md#shared-vector-lowering) when possible.
  Test equivalent inputs from the affected frontends. Keep model constants,
  quantization formats and dispatch policy in CFLLM.
- When folding instructions after register allocation, verify that every
  operand survives up to the consumer. Include a call with multiple computed
  arguments and intervening loads in the native regression. A correct
  expression in the netlist can still use a clobbered physical register.
- Express iteration independence and reductions in the model. Select the
  [schedule](../chapel.md#target-dependent-parallelism) for the actual shape
  and hardware. Check CPU SIMD tails and worker budgets, NVIDIA PTX warp
  participation, AMD HIP wave size and Apple Metal threadgroup limits as
  applicable. Guard specializations and keep a correct general path.
- Build project sources, tests and generators with CFabric. Follow the
  [build modes](../PLAN.md#what-only-cfabric-means) and disclose any vendor
  compilation, including driver JIT and MLX custom Metal kernels.

## Protect storage and state

- Validate [byte ranges](../safety.md#byte-ranges) before forming pointers.
  Use checked 64-bit arithmetic for sizes, offsets and strides. Check narrowing,
  packed block counts, scale spans and the last reachable byte independently.
- Prove writes are disjoint or enforce the operation's in-place rules.
  Keep mappings and buffers alive through the [last reader](../runtime.md#ownership-and-completion).
  Bound queues, scratch and parallelism. Test failure and cancellation.
- Preserve append order and publish each KV update exactly once. Keep the
  committed prefix valid on failure. Preserve local-only routing, request
  isolation, streaming order and backpressure when changing the server.

## Budget the full chat context

- Test a second turn with a real client. Count template tokens, tool schemas,
  reasoning history and tool results before prefill. Keep user text separate
  from tokenizer control IDs. Check JSON and SSE for the same tool call.
- Track the target context, attention selection budget, draft sliding window,
  output cap and HTTP byte limit separately. Exercise CLI overrides of TOML.
  Grow KV storage with the live sequence and keep the draft window large
  enough to hold uncommitted proposals without evicting committed inputs.
- Check the dense-to-sparse boundary and every incomplete compression group.
  Pool keys before normalization, use the group's first position for RoPE
  and preserve the causal tail after speculative rejection. Verify sparse
  scores, selected rows and values separately from tokenizer length tests.
- Reuse a prefix only after matching every token ID under the same model.
  Copy committed recurrent, convolution and index state with live KV rows.
  Report reused tokens separately from freshly evaluated prefill tokens.
- Test resumed chat on a fresh socket without a session ID and with the
  shipping worker count. Keep the last decoder available before signaling
  EOF. Check that cached plus fresh tokens equal the rendered prompt size
  in both JSON and the final SSE usage event.
- Save state before generation-only template markers when the next turn
  omits them. For local attention rings, protect every still-visible row
  that a speculative write can overwrite, including rejected proposals.
  Compare extensions and edits with a cold run after a full ring wrap.
- Match the draft state to the same prefix. DFlash2 needs its own complete
  sliding window. MTP pairs target streams at position `t` before the final
  mixer with the token at `t+1`. Snapshot before consuming the first uncached
  token and replay that boundary tile on a hit. Change the user turn, repeat
  the original turn and change a tool definition in the cache test.
  Greedy output can hide an incorrect draft because the verifier corrects
  it. Compare draft logits against serial prefill after changing the very
  first uncached ID and after both acceptance and rejection. Run
  `make check-qwen4-mtp check-dflash-window` with the two snapshots.

## Measure speculative decoding by committed output

- Check the draft vocabulary, mask ID, tapped target layers, block size and
  tensor shapes against the selected checkpoint. Keep the target authoritative.
  Compare emitted greedy IDs with target-only decoding on the same backend.
- Distinguish a draft shortlist from a capped target. Report the effective
  row counts after page rounding for both heads. Translate compact indices
  before scoring token transitions. Test a winner excluded by the draft
  and confirm that the target can still emit it. Rebuild prompt-dependent
  lists when a cached prefix receives a new suffix.
- For a sliced vocabulary reduction, reject invalid logits in every slice,
  even on a losing lane. Resolve equal scores by the original token order.
  Skip a slice only when its upper bound cannot change the selected set.
  Check ties across warp and slice boundaries and the last partial slice.
- Measure proposal length against verified tokens per tile. The trained
  [MTP head on Thor](../speculation-thor.md) worked best with one proposal
  in the tested cases. Compare corrections and bonus tokens on code and
  prose before assuming a longer speculative block will save time.
- For adaptive verification, measure how often the draft survives to the
  next tile boundary. Use corrected draft scores for scheduling only.
  Check low acceptance followed by a predictable run. Narrower tiles can
  trigger a token-count fallback even when every guess succeeds.
- Use the same expert policy on both sides of a verifier test. For example,
  run `./tests/dflash.sh --cuda etc/qwen4-exuo.toml --expert-mass 82`.
  Evaluate answer quality separately against the original eight-expert model.
- Test rejection at each position, full acceptance, the bonus token, both
  stop IDs, the remaining output limit and the context boundary. Ensure KV,
  recurrent state, convolution history and draft context represent only the
  committed prefix when resuming.
- Separate the committed anchor from tentative rows. Reuse scratch across
  layers when their lifetimes permit it. Compare the cost of recording and
  replaying compact updates with copying the entire recurrent state.
  When only the GPU consumes an update, check whether its producer can
  write every field on device. [Test scratch growth](../thor-routing.md#waits-and-replay)
  from a narrow tile to the maximum, then reuse it with a smaller stride.
  Starting with the widest case can hide missing driver symbols on resize.
  [The CUDA verifier test](../../tests/qwen4-verify.c) forces every commit
  length and checks the next round after the PLE ring wraps. Run it with
  `make check-qwen4-verify` and check generated output with
  `./tests/dflash.sh --cuda` on Thor.
- Bound workspace by the largest group consumed at once. The seven
  [DFlash2](../../src/models/dflash.c) proposals and up to eight target
  rows take turns using one eight-row logit buffer. Verify the last partial
  group and check that no outstanding reader needs it.
- Record proposals, accepted tokens, corrections, bonus tokens, verification
  cost and elapsed time. Count only delivered tokens in output throughput.
  Report prompt processing and time to first token separately from decode.
  Measure the wall time of a full block against generating the same output
  with speculation off.
- Convert a throughput goal to a time budget. At 200 delivered tokens/s
  each token has 5 ms. A verification tile that commits three tokens has
  15 ms for its share of drafting, verification, replay and delivery.
  Use the observed commit length when deciding which cost to tackle.
- Compare servers with [alternating requests](../../tools/bench-qwen4.sh)
  using `--pairs` and two loopback ports. Record the warmup separately,
  actual output counts, elapsed time and text equality. When outputs
  differ, check identical input IDs and intermediate logits before drawing
  conclusions about the implementation of a single kernel.

## Verify and commit

| Change | Evidence to collect |
|---|---|
| Kernel | Run `make kernels` and compare against the reference. Include tiny inputs, vector or block boundaries on both sides, odd strides, invalid spans, guard values and the actual model widths. |
| Compiler | Keep a reduced regression in `../cfabric`. Compare scalar and optimized outputs. Inspect the netlist or emitted instructions for loads, spills, branches and tails. Execute on each target claimed as verified. |
| Runtime or refactor | Run `make check` and the affected integration tests. Use `make check-local` with the Stories fixture, `make check-gguf check-safe` for formats and `make check-qwen4` with both snapshots. Record unavailable fixtures. |
| Performance | Start with `make bench` for the covered kernels. Add a focused benchmark for other paths. Measure cold setup, warm prefill and decode separately wherever affected. |

Alternate baseline and candidate runs with matching inputs, hardware, clocks,
thread counts and compiler options except for the change under test. Save
commands, revisions, raw samples, medians and spread. Time device completion
and report transfers separately. Check peak memory and the affected end-to-end
workload before making a [service performance claim](../PLAN.md#how-to-earn-a-performance-claim).

Commit each completed, tested change promptly with its regression test.
Keep unrelated work out of the commit. Record the required sibling compiler
revision when CFLLM starts depending on a new capability.

### Device lifetimes and compiler comparisons

For dependent kernels on one stream, keep intermediate rows resident until
the first host consumer. Preserve scratch and argument lifetimes through
completion. Count launches and waits separately. Shared host pointers can
still carry traffic when a trace reports zero explicit copies.

For kernel compiler comparisons, match the argument ABI, alignment and
reduction order. Check every output, time through completion and inspect
registers and spills alongside static instruction counts. Test launch ABI
changes with a helper whose arity differs from the entry point. See the
[Thor measurements](../thor-layers.md).

Choose prompt and verification tile widths independently. Count rejected
rows when benchmarking speculation. Test the first row beyond each former
limit, including split attention, routing masks and rollback.

When replacing a table lookup with register unpacking, inspect which
product the compiler contracts into an FMA. Check a cancellation case
whose sign depends on the rounded product and compare full outputs.

For asynchronous layers, keep every borrowed argument, pointer table and
activation alive through the first host consumer. Drain the stream on a
validation or allocation failure before that consumer. Test both initial
mapping and warm reuse, including KV growth. Separately time CPU page
preparation before launch and during device reads of the mapping.

### End-to-end timing and reuse

Measure the union of running kernels and the gaps between them. Never add
overlapping host wait time to device time. Report cold and warm requests,
whole-request waits and the measured interval for each gap total.
Require an end-to-end check even when every gap becomes smaller.

Cache immutable decoded weights and constants within the checkpoint
lifetime. Preserve the precision of the original expression. Skip unused
query rows only if all keys required by later queries are still built.
Test exact scores and rankings near ties on both sides of each dispatcher
boundary. See the [Thor reuse experiments](../thor-reuse.md).
