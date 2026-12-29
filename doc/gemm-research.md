# Prefill GEMM research: reverse-engineering ggml's zen4 Q4_K kernel

R1 notes from disassembling Ollama's `/usr/local/lib/ollama/libggml-cpu-zen4.so`
(symbols are exported; the library is stripped but dynamic symbols remain).

## What ggml actually does for prefill (n_tokens > 1)

- Entry: `ggml_gemm_q4_K_8x8_q8_K` (0x141910, ~25KB of code) via
  `ggml::cpu::repack::tensor_traits<block_q4_K, 8, 8>::compute_forward`.
  The "8x8" is the register tile: **8 weight rows × 8 tokens**.
- Weights are **repacked at load time** (`repack()` in the same traits
  class) into an interleaved tile layout. The inner kernel therefore
  contains **no nibble extraction**: loads are sequential
  `vmovdqa64` zmm loads from a staging area (the function allocates a
  0x1d48-byte stack frame and stages tiles through it).
- Inner math is `vpmaddubsw` (unsigned weights × signed Q8 activations)
  into **epi16 accumulators** — 256 static `vpmaddubsw` sites, with
  accumulators held both in zmm registers and in stack slots
  (`vmovdqa64 [rsp+...], zmm9` between groups). There is **no
  `vpdpbusd`** anywhere in the function.
- Epi16 partials are widened periodically with `vpmaddwd` (48 sites),
  converted with `vcvtdq2ps` (32 sites) and scaled with
  `vfmadd231ps`/`vfmadd213ps` (32 sites) using per-group weight
  scales and per-token activation scales. A shuffle network
  (`vpshufd`, `vperm2i128`, `vinserti64x4`, hundreds of sites)
  rearranges epi16 pair sums into epi32 lanes between stages.
- Activations are quantized to Q8_K (per-32-element scales) once per
  projection, same algebra as our integer prototypes.
- Decode (n=1) uses the separate `ggml_vec_dot_q4_K_q8_K`, which does
  use `vpdpbusd` — the GEMM and GEMV kernels are different code.

Counts in the 8x8 function (static): vpmaddubsw 256, vpmaddwd 48,
vcvtdq2ps 32, vfmadd*ps 32, vmovdqa64 301.

## Why our three VNNI attempts could not match this

All of ours expanded nibbles inside the hot loop (per group, per
row) and accumulated in FP32 lane domain with a convert+scale per
group per activation. ggml's kernel moves expansion to load time
(repack) and keeps accumulation in epi16 across groups, paying the
epi32 widening + FP scaling only periodically, with a shuffle
network to fix lane ownership between stages. The stack-staged
epi16 accumulators are deliberate: L1 store/load throughput is
cheaper than registers at 8x8 blocking.

## R2 prototype spec (our own repack format, not ggml's byte layout)

1. At model load (experimental path only), repack selected Q4_K
   matrices into tiles of 8 rows × 256 cols:
   `[superblock][group g][row r][32] int8` expanded weight bytes,
   plus `d[r][g] = scale*a_g` and `off[r][g] = min*b_g` FP32 arrays.
   Memory: same bytes as packed weights plus ~3% scales.
2. Kernel per tile: for token block of 8, quantize activations to
   Q8 (per-32 scales, existing `gg_quantize` algebra). For each
   group g: load the 8-token activation bytes (8×32B) once; for each
   row r: load weight bytes, `vpmaddubsw` into epi16 accumulators
   `acc16[t][r]` staged in a stack array; after each superblock,
   widen with `vpmaddwd`, convert `vcvtdq2ps`, scale and FMA into
   FP32 `acc[t][r]`, reset epi16 stage.
3. Gate (unchanged): streaming bench (377MB distinct weights,
   16 threads) must beat FP dot8's 379 GMAC/s by ≥1.5× (≥570 GMAC/s)
   before any integration is considered.

## Open questions for R2

- Exact epi16 overflow headroom: pair sums of u8×i8 products reach
  |15×127|×2 ≈ 3810 per lane pair; accumulating over 8 groups in
  epi16 (max ≈ 30k) fits int16 barely — hence ggml's periodic
  widening. Widen every superblock (256 cols) at most.
- Whether stack-staged epi16 accumulators beat register-only
  blocking on Zen4's store throughput — measure both variants.
- Repack cost at load (~seconds for 2.5GB) and whether to keep the
  original mmap (memory doubling) or replace it.

Status: R1 complete. R2 not started; FP dot8 remains the shipping
path. See also [XP](rules/XP.md) entries on the earlier VNNI attempts.
