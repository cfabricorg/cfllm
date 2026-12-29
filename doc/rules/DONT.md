# DONT — CFLLM mistakes to avoid

Review [memory traffic](#memory-and-locality), [numerical behavior](#safety-and-numerical-behavior),
[refactoring](#architecture-and-refactoring) and [evidence](#evidence)
alongside the [required practices](MUST.md). The [experiment log](XP.md)
records the measurements behind these checks.

## Memory and locality

- Don't infer zero transfers from a shared address space. A framework may
  pack weights, change precision or stage a contiguous copy. Check device
  placement, bytes moved and readback waits before splitting a projection.
  The [Apple probe](MUST.md#choose-the-accelerator-for-the-next-consumer)
  checks placement plans and numerical error. It cannot count DRAM traffic.
- Don't credit a 32-dispatch hot loop with the latency of a single cold
  projection. Keep device setup, single-call latency, amortized time and
  full-model throughput separate.
- Don't copy a mapped shard per request, transpose weights per token or
  expand a packed matrix to feed one dot product. Check whether a view,
  register conversion or bounded tile can feed the consumer directly.
- Don't materialize a temporary just to reduce it, reload `x[i]` for
  `x[i] * x[i]`, recompute an invariant scale inside a lane loop or clear
  an output that the next operation fully overwrites.
- Don't sweep the value cache once per output component when a row scan
  will do. In Qwen4 a 512-float stride jumps 2 KiB per token. Consume the
  contiguous 256-float head while its cache lines are hot.
- Don't allocate scratch, create threads, compile kernels or upload invariant
  weights in the steady-state token loop. Watch for hidden copies from
  argument marshalling, automatic packing, layout conversions and readbacks.
- Don't assume a larger tile, more workers or additional fusion will help.
  Check cache misses, register spills, occupancy, synchronization and the
  combined working set of concurrent requests.
- Don't merge two loads on a shared base address alone. `x[base+i]` and
  `x[other+i]` can name different rows. Check offset, storage identity,
  access type and intervening writes. Preserve volatile and atomic accesses.
- Don't assume an optimized inner loop wins at length one. A zero-fill,
  extra pass or launch can cost more than the work it replaces.
- Don't synchronize the entire GPU to collect one worker's output. A
  device-wide wait can make a short request wait for another sequence.
  Use the owning stream or a completion event.

## Safety and numerical behavior

- Don't trust checkpoint metadata or a raw C pointer to prove a span is
  valid. Don't check for overflow after computing `offset + count * width`.
  Don't truncate dimensions, clamp corrupt lengths or overread a tail.
- Don't remove a release-build guard without proving its condition on
  every path. Never use an assertion or a process trap to handle a malformed
  request that should return an error.
- Don't silently change accumulation precision, quantization group order,
  softmax stabilization, rounding, tie handling or the random stream.
  Don't loosen tolerances after a failure to make the new path pass.
- Don't assume two slices are disjoint because they have different pointers.
  Don't turn a recurrence into a parallel loop or let a partial workgroup
  skip a required collective.
- Don't let masked lanes read beyond the initialized KV prefix. Load a
  valid slot and give the extra lanes zero weight. When a later tile raises
  the softmax maximum, rescale both the accumulated mass and weighted values.
- Don't free, reuse or unmap buffers on submission or cancellation while a
  worker or device can still access them. Discard stale completions before
  they can publish results into a reused slot.

## Architecture and refactoring

- Don't put a warp width, CPU thread count or device selection in a portable
  model expression. Don't assume CUDA launch geometry also fits HIP or Metal.
- Don't require a vendor SDK, compiler or link library to build the CPU
  executable. Embedding PTX still requires a driver JIT for GPU execution.
- Don't duplicate an optimization in each frontend or teach the compiler
  to recognize a particular model name. Match the operation and prove the
  conditions under which the transformation is legal.
- Don't hide ownership transfers, copies, blocking waits or fallbacks inside
  a convenience wrapper. Don't silently switch compilers, change a public
  ABI or forward a local request to a remote service.
- Don't mix a mechanical move or rename with a new algorithm. Preserve the
  reference path and regression coverage while replacing an implementation.

## Evidence

- Don't pick a projection layout from the number of weight loads alone.
  Four FP32 activation vectors can cost more to read than four BF16 rows.
  [The M1 Max experiment](XP.md) included a scatter back to token order.
- Don't infer a faster decoder from a faster vocabulary kernel. Measure
  full forward passes separately and distinguish rows evaluated from
  tokens accepted by the verifier.
- Don't compare different shapes, precisions, expert counts, cache states
  or sampling settings as if they were the same workload. Include tails,
  small batches and cases that got slower.
- Don't count asynchronous submission as execution time, logical byte
  savings as measured bandwidth, or a hot microbenchmark as tokens per
  second. Identify exactly what the timer includes.
- Don't add host wait time to GPU execution time. They overlap. Separate
  CPU work between calls, launch-to-start delay and kernel duration on
  the timeline. A gap in one process can include another client's GPU work.
- Don't attribute a speedup to a lower launch count alone. Check useful
  work per launch, the remaining waits and the complete request. Report
  the range across runs on shared hardware alongside the median.
- Don't infer equivalent computation from matching checkpoint paths.
  Record active experts, routing thresholds, rounding and verification
  width. Dropping experts can change the continuation and the number of
  accepted draft tokens, even at temperature zero.
- Don't claim hardware support from generated PTX, HIP or Metal source.
  Distinguish emission, compilation, device execution and numerical agreement.
  Report skipped targets and tests explicitly.
- Don't call loading a draft checkpoint or matching a synthetic prefix
  speculative inference. Exercise real proposals, target verification and
  continued generation after a mismatch. A high acceptance rate can still
  lose time if verification rereads the target weights for every proposal.
- Don't roll back only the KV length. A rejected row can overwrite a PLE
  ring slot and mutate convolution history and DeltaNet memory. Compare
  the live state with serial execution after continuing from a correction.
- Don't size a conversion buffer from the target model's largest projection.
  The Qwen4 draft concatenates five 2,048-element inputs. An 8,192-element
  target scratch row is too small for that 10,240-element input.
- Don't count masked slots, rejected guesses, EOS or buffered tokens the
  client never received toward a tokens-per-second goal. Don't apply a
  greedy verifier to stochastic sampling.
