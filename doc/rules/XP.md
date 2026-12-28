# XP — lessons from inference experiments

## GPT-OSS 20B on Apple M1 Max

On 2026-12-28 we compared CFabric `255f92a55` Chapel kernels on the
same mapped GPT-OSS 20B GGUF. CFabric emits Metal Shading Language.
The [Metal loader](../../src/kernels/gptoss-metal.h) compiles that source
in process with `newLibraryWithSource`. The normal build needs no
standalone Metal compiler. Offline AIR inspection is a separate step.

### Count both sides of the dot product

For four products at one column, sharing one FP32 activation across
four BF16 weights takes 4 + 4 × 2 = 12 logical input bytes. Sharing one
BF16 weight across four FP32 activations takes 2 + 4 × 4 = 18 bytes.
Caches and load coalescing affect the actual memory traffic.

We tried the second layout for four-token Q/K/V and attention output.
It also needed temporary storage and a scatter back to token order.
All four projections matched the existing outputs bit for bit. Across
eight alternating pairs of 100 dispatch sequences on layer zero, the
median GPU time rose from 618 µs (555–765 µs) to
735 µs (612–975 µs). We kept the original layout. This comparison measures the
whole change, including the scatter.

### Specialize the vocabulary projection

The [Chapel vocabulary kernel](../../src/kernels/gpt_vocab.chpl) takes
one 2,880-element FP32 state and 201,088 contiguous BF16 rows. CFabric
tiles four rows per SIMD group and accumulates in FP32. The Metal grid
interleaves token groups that read the same weights. Each token gets
one contiguous output slice. This removes zero bias and residual inputs
from the small batches and the separate four-token winner layout.

GPU time in milliseconds per projection, median and range across six
rotating runs of eight dispatches each, including the first run.

| Tokens | Previous | Specialized |
|---:|---:|---:|
| 1 | 5.00 (3.46–5.45) | 4.41 (4.15–6.03) |
| 2 | 10.66 (9.09–11.99) | 7.70 (6.46–10.78) |
| 3 | 14.33 (13.74–23.93) | 12.40 (10.68–16.99) |
| 4 | 20.63 (18.02–27.07) | 16.57 (14.73–17.89) |

A later regression run reversed the result at widths two and three.
The specialized kernel took 7.32 and 10.35 ms against 5.40 and 8.47 ms.
Check the device and workload before assuming a win.

### Measure the full decoder separately

We alternated the old and new vocabulary paths in one process. Each
sample ran 12 forward passes from position zero with a 2,048-token
context, using the first one or all four IDs from `[42, 17, 81, 39]`
at each step. After discarding one warmup pair, six pairs gave these
median rates and ranges. Every predicted ID matched.

| Rows per pass | Previous rows/s | Specialized rows/s |
|---:|---:|---:|
| 1 | 37.73 (28.58–38.81) | 38.91 (30.72–42.72) |
| 4 | 44.04 (42.71–44.51) | 43.56 (41.86–45.51) |

The spread exceeds the median differences. These runs show no clear
overall speedup. They measure evaluated rows and exclude tokenization,
acceptance, streaming and completion replay.

### Repeat the checks

With the GGUF linked at `build/models/gpt-oss-20b.gguf`, run
`make check-gpt-oss-metal` for a warmed timing sample and equality of
every logit at widths 1–4. The [test](../../tests/gptoss-metal.m) maps
the old four-token layout back to logical token and row indices.
Run `make check-gpt-oss-verify` to compare greedy continuations after
each rejection length at positions 0 and 127 and test KV growth.
Use the [engineering checklist](MUST.md) and [review notes](DONT.md)
when adding measurements for another device.
