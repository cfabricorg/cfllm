# CPU projection experiment

On [one Jetson AGX Thor CPU core](#shared-vector-lowering-on-thor),
visiting adjacent weight columns produced the largest saving.
Vectorizing that loop cut time by another factor of roughly three.
With matched loop order and vectorization, [Chapel](../../../cfab/bench/linear.chpl),
[C](../../../cfab/bench/direct.c) and [Fab](../../../cfab/bench/linear.fab)
were within run-to-run variation. This measures a projection. See
[request benchmarks](../../testing.md#benchmark-generation) for generation.

Run the [harness](../../../cfab/bench/run.sh) from the repository root with
a CFabric supporting Chapel C pointers, indexed reductions and Fab sums.
The script uses the internal Linux ARM64 object linker. Set `CFABRIC` to an
absolute path to override the sibling checkout.

```sh
./cfab/bench/run.sh
# Repeat on a single Thor core and show which loops vectorized.
CF_SIMD_DEBUG=1 taskset -c 6 ./cfab/bench/run.sh
```

## Matched schedules

All paths compute row-major FP32 X[M,K] times W[K,N] into disjoint Y[M,N].
The caller supplies valid dimensions and raw pointer spans. Timing includes
output initialization. W stays unpacked. All paths accumulate in increasing K.

| Output label | Loop order | Inner operation |
|---|---|---|
| `direct` | M, N, K | Sum one output at a time, reading W with stride N. |
| `indexed` | M, K, N | Update adjacent outputs with `y[dst+i] += a * w[src+i]` using integer row offsets. |
| `rows` | M, K, N | Use precomputed row pointers as controls in C and Fab. |

The [driver](../../../cfab/bench/compare.c) checks all eight paths against an
integer oracle using values and partial sums exactly representable in FP32.
It tests three empty shapes, 33 tail cases and all timed shapes with an
offset output and guards on both sides. Each process warms the kernels and
rotates their order over nine samples. The three timed shapes use 25, 4 and 2
calls per sample respectively. These inputs expose indexing errors. Test
rounding, nonfinite values and real weights separately.

## Shared vector lowering on Thor

**Median microseconds per projection** on one Jetson AGX Thor CPU core
(Linux ARM64, core 6, `schedutil` governor). Each cell is the median of nine
process medians. We alternated baseline and patched executables. We used
CFLLM harness `ca2fbab`, CFabric `0aa5108d` and the same compiler sources with
just `bb161099` and `8b95baaf` applied. All three frontend objects and the
driver linked with CFabric with an empty tool search path. The
[per-run medians](thor-projection.csv) include both builds and all eight
paths. Each `run` pairs one `baseline` invocation with one `after` invocation.

| M × K × N | Frontend | Direct, patched | Indexed, before | Indexed, patched | Indexed speedup |
|---|---|---:|---:|---:|---:|
| 1 × 257 × 513 | Chapel | 90.87 | 51.49 | 17.48 | 2.95× |
| | C | 92.14 | 51.27 | 17.13 | 2.99× |
| | Fab | 91.42 | 51.32 | 17.52 | 2.93× |
| 1 × 1024 × 1024 | Chapel | 1831.59 | 420.88 | 120.05 | 3.51× |
| | C | 1835.48 | 421.63 | 120.93 | 3.49× |
| | Fab | 1833.07 | 415.79 | 119.75 | 3.47× |
| 16 × 256 × 512 | Chapel | 1886.24 | 890.86 | 271.33 | 3.28× |
| | C | 1888.67 | 889.05 | 274.54 | 3.24× |
| | Fab | 1885.00 | 888.70 | 270.90 | 3.28× |

For the middle shape the patched indexed times ranged from 119.68 to
122.98 µs in Chapel, 119.66 to 136.13 µs in C and 119.50 to 123.42 µs
in Fab. The differences between languages fall within the run-to-run
variation. Row-pointer controls already used NEON. They went from 120.53
to 123.54 µs in C and from 120.61 to 120.81 µs in Fab.

The [shared lowering](../../cfabric.md#shared-vector-lowering) produced two
four-lane NEON `fmla` instructions per indexed iteration for each frontend.
The compiler still needs the contiguous schedule in the source. For Chapel
the full 15.3× difference between 1831.59 and 120.05 µs combines a loop
reordering with vectorization. Only the 3.51× comparison keeps the source
fixed. This experiment measures one CPU kernel. GPU execution, multicore
scaling and token throughput require separate tests.

## Earlier C and Fab experiment on Thor

CFabric `ea4589a3` on Linux ARM64. Median of nine pinned runs in microseconds
on core 6. Here “Fab indexed sum” corresponds to today’s `fab_direct`.

| M × K × N | C direct | Fab indexed sum | C rows | Fab rows |
|---|---:|---:|---:|---:|
| 1 × 257 × 513 | 92.41 | 92.10 | 17.15 | 17.15 |
| 1 × 1024 × 1024 | 1829.48 | 1833.52 | 121.49 | 120.20 |
| 16 × 256 × 512 | 1874.07 | 1873.15 | 279.69 | 275.29 |

The comparison that isolates language overhead is within each pair. The
comparison between pairs measures scheduling. On this host the row loops
use NEON vector multiply-adds. The direct forms walk W with a stride of N
floats. These are single-core measurements at variable clocks. No claim
about multicore speed, vendor BLAS or end-to-end inference follows from them.

## Parallel ReLU experiment

Run from the repository root on 64-bit Linux. Each command prints elapsed
nanoseconds for 32 out-of-place FP32 calls after a warmup. Check the exit
status, since the program verifies all 4,194,307 results after timing.
Use a CPU set available on your machine. Add `--explain-parallel` on a
separate run to inspect the alias guard and active worker count.

```sh
taskset -c 4-7 ../cfabric/cfabric cfab/bench/relu.fab
taskset -c 4-7 ../cfabric/cfabric --parallel=4 cfab/bench/relu.fab
```

On the same Thor, median of seven alternating runs with CFabric b9b1f98c
was 82.41 ms serial and 36.02 ms with four workers (2.29×). Before the
chunk change, the four-worker median was 252.87 ms. With 32 interleaved
chunks, consecutive writes by one worker were 128 bytes apart and workers
could share cache lines. Contiguous chunks give each worker adjacent
writes. Thread startup, synchronization and runtime alias checks are timed.
This change applies to both Fab and C. It measures worker scaling on a
large array. Small tensors and fused operations need separate measurements.
