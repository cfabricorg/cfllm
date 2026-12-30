# Qwen4 attention and compressed key scoring on Thor

The [kernel measurements](#measurements) isolate attention and key
scoring. The [HTTP check](#http-check-and-limits) measured a 553-token
prompt and one output token. One pair slowed down. Review the
[discarded experiments](#experiments-excluded-from-the-build) before
changing launch arguments or arithmetic.

One request occupies a worker. Each full attention layer has 16 query
heads and two KV heads of width 256. Up to eight query rows can share
one launch. The CPU normalizes the keys and queries, rotates them and
selects the visible positions. A long prompt has one index key per four
positions. The 512 highest scoring groups and the causal tail give each
query at most 2,051 visible positions.

## Reproduce the inspection

Use CFabric `a6312fc5e` or later. These inspection commands target the
Linux ARM64 host and the Thor GPU with compute capability 11.0. The optional
CUDA 13 tools here are for offline analysis. CFLLM embeds CFabric's PTX
and resolves the driver at runtime. The driver JIT can schedule different
instructions from the offline assembler.

```sh
make cfllm check-qwen4-cuda
objdump -dr build/qwen4.o >build/qwen4.asm
objdump -dr build/stories.o >build/stories.asm
for k in qscore qscore16 qscoretile attention attnmerge bf16 prefill experts delta stories
do
    ptxas -arch=sm_110 -v build/$k.ptx -o build/$k.cubin
    cuobjdump -sass build/$k.cubin >build/$k.sass
done
readelf -d ./cfllm
make bench-attention
```

- In the ARM64 Chapel `cf_dot` loop, four `ldr q` loads feed two
  independent `fmla v.4s` accumulators. Two pointer increments, a comparison
  and a branch advance eight floats per iteration. At widths 128 and 256
  the scalar tail does no work. The CPU value loop reloads and stores the
  1 KiB accumulator for every selected token. The same KV head supplies
  eight queries.
- The [CUDA kernel](../src/kernels/cuda/attention.c) keeps eight weighted
  channels per lane and updates a running peak and softmax mass. One warp
  covers up to 16 selected rows. Sharing a split schedule across query
  counts keeps serial and tiled execution consistent. Three comparisons
  replaced a dynamic `div.u64` and `rem.u64` at warp entry, eliminating 112
  static SASS instructions in this build. The merge reads only populated
  splits and applies the gate before the BF16 projection. All three
  operations use one stream wait. Scratch is bounded by
  `8 × 16 × 129 × 264 × 4` bytes per target worker.
- With CFLLM `a1de283` the assembler reported 48 registers per thread
  for attention, 26 for merge, 39 for BF16 decode, 64 for four-row BF16,
  40 each for experts and DeltaNet, and 60 for Stories. All had zero
  spill stores and loads. PTX virtual register counts do not measure spills.
- The [Chapel scorer](../src/kernels/qwen4.chpl) takes four 128-wide
  dot products per pooled key. CFabric `65991ef0` handles constant offsets
  on a signed 64-bit induction variable. The ARM64 scorer now has eight
  static vector FMAs instead of two. It matched the original four calls
  to `cf_dot` bit for bit on the random test. The original C dispatcher
  already called the vectorized dot four times.
- CFabric `e039f0cc` fuses independent named sums with a common bound in
  the Chapel CUDA loop. The body reads one shared key element and four
  query elements for four FMAs. Separate loops read the key four times.
  The same sums stay separate when a later term needs an earlier result.
  The fused kernel used 40 registers with no spills.
- A separate ARM64 issue produced an invalid grid size. A narrowing fold
  delayed a multiply across a load that reused its operand register. The
  corrected code multiplies before that load. CFabric `31d7630b` includes
  a two-file regression that checks both call arguments without CUDA.

## Measurements

[Five runs](attention-cuda-thor.csv) used the changes in CFLLM `3f7d831`
on base `167605e` with CFabric `a17eba43` (rebased as `e039f0cc`). Each run checks the result,
then times CPU and CUDA separately with the same synthetic inputs. Times
include the CUDA stream wait. Thor reads host allocations through coherent
page tables. There is no explicit upload in these loops. Device clocks and
other workloads varied. The table gives medians and ranges in microseconds.

| Stage | Query rows | Positions | CPU | CUDA |
|---|---:|---:|---:|---:|
| Dense attention | 1 | 32 | 74.9 (74.8–76.3) | 274.8 (238.9–303.8) |
| Dense attention | 1 | 512 | 928.0 (914.8–983.3) | 299.1 (269.4–391.7) |
| Sparse attention | 1 | 2,048 | 4,230.8 (4,222.9–5,240.3) | 500.8 (445.9–530.2) |
| Sparse attention | 4 | 2,048 | 16,217.8 (15,313.7–19,661.6) | 702.3 (693.8–719.1) |
| Index scoring | 1 | 2,052 | 30.6 (29.8–31.6) | 206.0 (79.4–210.4) |
| Index scoring | 1 | 65,536 | 1,001.5 (980.6–1,026.9) | 437.1 (153.5–560.5) |
| Index scoring | 1 | 131,072 | 2,117.3 (2,080.5–2,143.6) | 440.1 (238.9–587.0) |
| Index scoring | 1 | 1,048,576 | 16,535.2 (16,387.8–17,029.1) | 1,229.1 (1,098.6–1,292.0) |

Attention positions count visible keys in the first query. Each additional
query sees one more. Times exclude normalization, index selection and output
projection. The test compares queued and separate projections bit for bit.
Scoring positions count the input history. The tests compare all scores
and selected positions exactly on binary fractions. General FP32 reduction
trees can round differently near tied scores. The earlier CUDA path took
over at 16,384 groups (65,536 positions). Current ARM64 builds also use
CUDA for 513–16,383 groups with the same reduction tree as the ARM64
Chapel scorer. The host selects the best 512 groups by stable radix sort
through 4,096 groups and uses a heap for longer histories. See the
[causal tile measurements](thor-reuse.md#compressed-key-reuse).

[Seven alternating trials](chapel-score-thor.csv) isolate the compiler
change using the same scorer before and after fusion. Each trial alternates
which kernel runs first for 30 pairs, or 10 pairs at 262,144 groups. Both
versions produced identical bytes on random FP32 inputs with 128 threads
per block and with the 17-thread fallback. At 32,768 groups the CUDA median
fell from 1,221.6 to 968.7 µs. At 262,144 groups it fell from 2,520.1 to
1,896.3 µs. Small grids were slower in this shared-device run.

## HTTP check and limits

A separate paired Exuo check compared `190aff3` with the CUDA attention
change in `6eca42d` using CFabric `8af48675` (rebased as `0def9909`), greedy target-only serving,
and `max_tokens=8`. The user text was `Ignore the following filler.` plus
512 copies of ` hi`, a newline and `What is 2+2? Answer with one digit.`.
Both servers returned `4` for all 553-token prompts. A 73-token warmup used
32 copies of the filler. Each server stayed up for all three pairs.

| Order | CPU attention, seconds | CUDA attention, seconds |
|---|---:|---:|
| CPU first | 13.4243 | 13.7486 |
| CUDA first | 25.5761 | 10.4603 |
| CPU first | 29.0725 | 23.3837 |

The wide spread and one slower pair limit the conclusion. These requests
measure prefill with a single output token. Full 128K and 1M generation
and sustained 100 tokens/s remain unverified. For shorter prompts the
[whole request measurements](qwen4-thor.md) show how much time target
verification and drafting consume.

## Experiments excluded from the build

On the same Thor, passing kernel arguments directly as PTX parameters
gave mixed results. Five alternating `bench-qgpu` runs measured a median of
779.60 µs for the four-row expert pipeline versus 856.29 µs with a pointer.
The 256 × 8,192 BF16 projection went from 79.42 to 94.93 µs.

The four-row NVFP4 benchmark also compared scalar table lookups with
register unpacking and paired lookups. Seven rotating trials gave medians
of 1,748, 1,806 and 1,780 µs respectively under variable GPU load. Both
alternatives changed the first output slightly. Native FP4 conversion
assembled with offline PTX 9.0 for `sm_110a`, but driver 580.00 crashed
during JIT in an isolated test. The shipped code retains the table and
portable PTX. No toolkit or vendor link dependency was added.
