# CPU projection experiment

Run [the projection harness](../../../cfab/bench/run.sh) from the repository root
with a CFabric containing the Fab indexed-sum frontend.

```sh
./cfab/bench/run.sh
```

Set `CFABRIC` to an absolute path to override the sibling checkout. The
script uses the internal Linux ARM64 object link path. Run
`taskset -c 6 ./cfab/bench/run.sh` to repeat the pinned Thor experiment.

Each kernel computes row-major FP32 X[M,K] times W[K,N] into disjoint Y[M,N].
The direct forms implement the indexed definition. The row forms exchange
the column and reduction loops so adjacent vector lanes update independent
columns. The reduction still visits K in order. Initialization is timed.
Nobody packs W. These are CPU implementations using raw pointer contracts.
The caller supplies valid spans, dimensions and non-overlapping storage.

The harness checks all outputs against an integer oracle using small exactly
representable values. It includes zero extents, 33 tail cases, a deliberately
offset output and guards on both sides. It warms each path, rotates timing
order over nine samples and reports median microseconds per call. This checks
indexing and loop tails. It does not characterize rounding on real weights.

## Jetson AGX Thor, Linux ARM64, CFabric ea4589a3

Median of nine pinned runs in microseconds on core 6.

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
