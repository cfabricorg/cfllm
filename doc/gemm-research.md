# Prefill GEMM research: 8x8 tile design for CPU Q4_K

Design notes for a possible tiled prefill kernel for dense Q4_K
projections on CPU. This is a research branch (`prefill-gemm`); the
shipping path remains the chunked FP32 dot kernels in
`src/kernels/ggdot.c` / `src/kernels/ggavx.c`. See
[CPU performance](flash.md#cpu-performance-sophon-4b-on-ryzen-9-7950x3d)
for measured baselines.

## Problem

At 256-token chunks the FP32 dot8 kernel sustains ~450 GMAC/s
streaming Q4_K weights (16 threads), roughly 16% of AVX-512 FMA peak.
The instruction budget per group of 32 weights is dominated by
nibble expansion and FP32 conversion, repeated for every activation
group. A tiled GEMM formulation attacks both costs:

- **Load-time repacking.** Expand Q4_K weights once, at load (or
  first use), into tiles of 8 rows × 256 columns stored as plain
  INT8 bytes plus per-group FP32 scale/offset arrays. The hot loop
  then contains no nibble extraction; loads are sequential 64-byte
  vectors.
- **Epi16 accumulation.** `vpmaddubsw` (unsigned weights × signed
  Q8 activations) accumulates into epi16 lanes staged in registers
  and a stack tile. Pair sums are bounded by |15×127|×2 ≈ 3810, so a
  superblock of accumulation fits int16; widen with `vpmaddwd` and
  convert to FP32 with per-group scales every superblock (256 cols)
  at most.
- **Register tile 8 rows × 8 tokens.** Activations for the 8-token
  block are quantized to Q8 (per-32 scales) once per projection and
  reused across all row tiles from L1.

## R2 prototype spec

1. Repack format (ours): for each tile of 8 rows × 256 cols, store
   `[group g][row r][32] int8` expanded weight bytes, plus
   `d[r][g] = scale*a_g` and `off[r][g] = min*b_g` FP32 arrays.
   Memory overhead vs packed Q4_K is the expansion to 1 byte per
   weight (~2.3× for Q4_K) plus ~3% scales; a production version
   would need to decide between keeping the mmap and an owned buffer.
2. Kernel per tile: for an 8-token block, for each superblock,
   for each group: load activation bytes once, then for each row
   load weight bytes and `vpmaddubsw` into epi16 accumulators
   staged in a stack array; after the superblock, widen
   (`vpmaddwd`), convert (`vcvtdq2ps`), scale by
   `d[r][g] * activation_scale[t][g]`, and FMA into FP32
   accumulators `acc[t][r]`; subtract `off[r][g] * activation_sum`.
3. Gate (unchanged): streaming bench (377MB distinct weights,
   16 threads, 64 activations) must beat FP dot8's ~450 GMAC/s by
   ≥1.5× before any integration is considered. Hot-cache results
   do not count (see [XP](rules/XP.md) for prior integer-dot
   attempts that won hot-cache benches and lost in situ).

## Open questions

- Epi16 overflow headroom across a superblock: widen every
  superblock at most; measure whether stack staging beats
  register-only blocking on Zen 4 store throughput.
- Repack cost at load for a 2.5GB model (seconds), and whether to
  keep the original mmap alongside the repacked copy.
- Whether the same tiling helps Q6_K (16-element groups) enough
  to justify a second kernel variant.

Status: R2 prototype measured and rejected (see below). FP dot8
remains the shipping path.

## R2 result (measured, rejected)

The bench prototype (`build/bench-r2.c`, not committed as production
code) repacked a 377MB Q4_K matrix into the format above (0.30s) and
ran the dpbusd lane-domain kernel at 8 tokens × 8 rows. Streaming
results, 16 threads: **258 GMAC/s vs FP dot8's 443** — below the
570 GMAC/s gate by more than 2×, and the prototype also had a
correctness bug in the offset terms that was not worth chasing at
that speed. The structural reason: expanding nibbles to INT8 bytes
streams 1.78× the DRAM traffic of the packed format (671MB vs 377MB
per pass), and at ~32GB/s aggregate streaming bandwidth that caps
the int8 kernel near 260 GMAC/s regardless of instruction count.
Any viable integer GEMM here must keep weights packed (4-bit) in
memory and expand in registers, which brings back the expansion
cost that made the earlier attempts parity-bound. This closes the
integer-GEMM direction on this CPU for now.
