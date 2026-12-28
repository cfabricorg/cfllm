# From indexed sums to scheduled tensors

This [Fab experiment](README.md) provides a comparison for the [Chapel roadmap](../chapel.md).
The first target is [linear](../../cfab/examples/linear.fab). Its author should write
the indexed definition once. CFabric should derive both schedules in the
[executable experiment](../../cfab/bench/linear.fab) and explain its choice.

## What runs today

Classic Fab supports this kernel body with signed integer dimensions and
raw pointers. The caller must validate lengths, offsets and aliasing.

```fab
for row in 0..<m:
    for col in 0..<n:
        value: f32 = sum(inner in k, x[row*k + inner] * w[inner*n + col])
        y[row*n + col] = value
```

The typed initializer chooses the accumulator. The frontend emits counted
loops with a zero initial value and no intermediate array. It accepts
multiple fresh axes, as in `sum(r in 3, s in 3, ...)`. The current lowering
inherits the compiler's arithmetic optimizations. It provides no strict
floating-point profile. A negative signed bound currently executes zero
iterations. Model shape validation must reject negative dimensions.

The [ReLU example](../../cfab/bench/relu.fab) exercises conditional branches and
automatic parallelization. With `--parallel=4`, eligible array loops over
`0..<n` can retain i64 indices when n is i32. CFabric verifies memory
accesses, checks possible overlap at runtime and partitions the range
into contiguous chunks. General dynamic i64 extents still need wider
proofs. Use `--explain-parallel` to check a particular loop.

## The next compiler boundary

Keep this proposed expression intact through shape and effect checking.

```fab
return tensor[m in M, n in N]:
    yield sum(k in K, x[m,k] * read(w, k, n))
```

* Bind M, K and N from the input types. Give each axis a fresh identity
  scoped to its body. Diagnose duplicate axes, rank mismatches and
  inconsistent extents at their source spans. An extent is evaluated once.
* Represent output axes and reduction axes separately. Record each access
  as a base, offset, logical indices, physical strides and encoding.
  Carry the accumulator type, contraction policy and reduction order.
  Keep `read` logical until selecting a compatible weight implementation.
* Require pure expressions in `yield` and `sum`. Each output coordinate
  has a single owner. A model binding uses `=` and is immutable. Keep
  classic Fab's `:=` and mutable locals for existing code. Keep one
  half-open spelling in new examples, `..<`. Legacy `..` stays exclusive.
* Check shape products, byte spans and output ownership before dispatch.
  M or N zero needs no accesses. K zero writes typed zeros without reading
  either input. Reject illegal overlap before writing. A failed performance
  guard may select another legal implementation in the deployment plan.

## Derive a CPU schedule

For dense row-major FP32, compare the cost of the direct fold with a
column tile. The tile owns a row segment, initializes its accumulators,
then visits K in order. Each step broadcasts one X value and reads
adjacent weights. Vectorize across columns and handle the final partial
tile without reading beyond W. Store each output once when the tile fits
registers. This preserves the per-output K order. Contraction still needs
separate permission from the math profile.

Split a prompt across rows. For single-token decode, split wide outputs
across cache-line-aligned column tiles when work outweighs dispatch cost.
Do not split K by default. It requires partial buffers, synchronization and
a specified combine order. Join before publishing the result or reusing
storage. A nested kernel must respect the caller's worker budget.

The compiler should report the chosen axis order, vector width, tile size,
scratch bytes, worker count and failed guards. Use the same typed operation
for a GPU implementation with separate layout and synchronization checks.
Keep thread counts, device names and tuning parameters out of model code.

## Acceptance criteria

1. Compile the portable FP32 operation and run the [projection cases](bench/README.md)
   without a handwritten schedule. Reject inconsistent K, overflowing
   spans and overlapping output. Test noncontiguous views separately.
2. Check cancellation-heavy inputs, NaNs, signed zero, subnormals and
   rounding against the declared math profile. Repeat with different
   worker counts and verify determinism where promised.
3. Compare against both direct and tuned C with matching layout, math,
   compiler, cores and packing costs. Measure small decode and large
   prefill separately. Report end-to-end costs for a second operation
   such as a fused bias and activation, including temporary bytes avoided.
   A win over direct C alone establishes a scheduling opportunity.
