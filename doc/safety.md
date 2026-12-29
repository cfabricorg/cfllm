# Memory and numerical safety

These are requirements for [the gateway](server.md), [runtime](runtime.md) and
[model library](chapel.md). The current compiler enforces only a subset.
Reject statically invalid uses at compilation. Keep checks for dynamic inputs
in release builds. Remove a check only when its preconditions hold on every
path that can reach the access.

For review, check [byte ranges](#byte-ranges) before creating views,
[ownership](#ownership-and-parallel-access) before sharing them and
[numerical contracts](#numerical-contracts) before changing arithmetic.
Pair the [acceptance tests](#acceptance-tests) with the relevant
[reference checks](testing.md#chapel-and-numerical-references).

## Byte ranges

Treat request lengths, file offsets, tensor dimensions, strides and allocation
sizes as untrusted until validated. Use checked 64-bit arithmetic. Check each
conversion to a narrower index or platform size before using it. For a dense
array of fixed-width elements, validate a half-open range as follows.

```text
require width > 0
require offset <= file_size
require count <= (file_size - offset) / width
end = offset + count * width
```

All inputs here are unsigned. The subtraction happens only after checking
the offset. The final multiplication and addition now fit. A zero count at
EOF is legal and permits no load. Validate alignment, dtype and actual
backing storage separately. For strided views check the lowest and highest
reachable byte, including negative strides. Packed tensors need their own
group counts, scale spans and tail rules.

Malformed input should return a request or model-load error before a pointer
is formed. Reserve explicit wrapping arithmetic for algorithms that require
it. Never clamp a malformed length to make it fit. Check float-to-integer
conversions for finite values, rounding and range.

## Ownership and parallel access

- A mapping owns its storage. A view borrows it and carries its extent,
  alignment, permissions and lifetime. Shared readers may coexist. An
  exclusive writer requires disjoint storage or an operation that explicitly
  permits the proposed in-place update.
- Track views through calls, channel transfers, callbacks, early returns and
  cancellation. Hold an owner until the last borrow ends. Keep unsafe driver
  and foreign calls in small adapters with documented obligations.
- Prove disjoint writes or guard the optimized path at dispatch. When the
  program permits it, use a legal serial implementation if independence
  cannot be proved. Reject a violated explicit precondition. Do not elide
  task joins, workgroup barriers or [device completion](runtime.md#ownership-and-completion).
- Queue closure must release blocked producers and consumers. Check page
  generations at submission and completion. A cancelled request loses its
  right to publish while its submitted work may still hold storage.

## Numerical contracts

Choose a policy per operation before tuning. Record storage type, accumulator
type, rounding points, exceptional values, reduction order and permitted
transformations. Start with FP32 accumulation for FP16 and BF16 inputs.
Quantization, reduced accumulation precision and approximate functions each
need explicit approval in the operation's policy.

| Policy | Kernel requirements | Comparison |
|---|---|---|
| Reference | Preserve specified order, rounding and math routines. Keep multiply and add separate where specified. | Compare with an independent scalar implementation. Reject unsupported strict behavior. |
| Deterministic | Pin the reduction tree, routines and random stream for the recorded target and schedule. | Require bitwise repeatability on that configuration. Check other targets against the declared tolerances. |
| Throughput | Permit only named changes, such as FMA contraction or regrouping partial sums. | Set absolute and relative tolerances before measurement. Check per-layer values, logits and end-to-end quality. |

For example, assigning different output columns to CPU workers can preserve
each column's accumulation order. Splitting one dot product across GPU lanes
usually changes that order. A schedule that needs reassociation must be
excluded when an operation requires a fixed left-to-right sum.

For finite results require `abs(actual - ref) <= atol + rtol * abs(ref)`.
Check masks, indices and lengths exactly. Test NaNs, infinities, signed
zero, empty masks and ties explicitly. The [earlier numerical proposal](cfab/README.md#numerical-contracts)
gives concrete masked-softmax and packing cases.

## Acceptance tests

| Stage | Required cases |
|---|---|
| CPU build | Exact end at 5 GiB, empty range at EOF, one byte beyond EOF, multiplication overflow, addition overflow and zero width. Reject invalid narrowing before allocation. |
| Ownership | Reject a second release, release under a live borrow, escaped stack storage, conflicting writes and unjoined transfers. Compare cleanup on successful and failed calls. |
| Service | Saturate the queues, cancel at each handoff, replay stale completions and drain to the original number of live handles. |
| Kernel | Check zero extents, odd tails, misalignment, repeated page IDs and invalid group sizes. Compare optimized output to the reference under the selected policy. |
| Device | Reject divergent collective participation. Inject a late or failed event and prove that no page is reused early. Verify the last partial tile on real hardware. |

## Compiler limits observed on Linux ARM64

CFabric 1.6.0's restricted C `--checked` accepted a read followed by release
and rejected release before the final read. Ordinary C `--overflow-checks`
preserved unsigned wraparound. It could not be combined with `--checked`.
A runtime trap can terminate the service, so input validation needs a
recoverable error path even where traps are available.

Test the loop transformations with boundary values too. In CFabric,
`8b95baaf` keeps a bound near `INT64_MIN` from wrapping when computing
the last vector or unrolled iteration. `6264af28` checks the stride before
multiplying it by four. A loop starting at zero with bound 7 and stride
6,148,914,691,236,517,206 must run exactly once. Both regressions matched
Clang with normal compilation, `--no-simd` and `--overflow-checks`. See
`indexed_axpy` and `wide_unroll_stride` in the sibling compiler's
`tests/core/test_correctness_fixes.py`.

A temporary Rust validator using `checked_mul` and `checked_add` passed the
six range cases above, both standalone and from C with explicit panic
runtime support. Repeat them in Chapel and the C ABI before accepting those
implementations. See [compiler work](cfabric.md#shared-verification).
