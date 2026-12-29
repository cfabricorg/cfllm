# CFLLM measurements

Each row covers one [coding conversation](../ai-benchmark-chat.txt). See [how to reproduce it](../ai-benchmark.md).
The [README](../../README.md#measured-generation-speed) uses the median decode rate of the five follow-ups. The first turn pays for a fresh context.

## Chat by turn

Turn rates are decode tok/s. Follow-up output tok/s divides all tokens on turns 2–6 by their combined wall time, including prompt processing. Cached counts include repeated prefixes across turns. Draft counts show accepted tokens over proposals. Capped counts include all six turns. The [JSONL files](chat) retain every timing and hash.

### NVIDIA Jetson AGX Thor (CPU)

| Model | Turn 1 | 2 | 3 | 4 | 5 | 6 | Follow-up output tok/s | Cached | Drafts | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Falcon-E 1B | 35.00 | 32.97 | 37.84 | 23.56 | 25.73 | 22.75 | 19.99 | 6863 | 1203/1356 | 6/6 |

### NVIDIA Jetson AGX Thor (CUDA)

| Model | Turn 1 | 2 | 3 | 4 | 5 | 6 | Follow-up output tok/s | Cached | Drafts | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BitNet 2B | 53.85 | 50.94 | 49.07 | 50.04 | 61.35 | 45.73 | 32.09 | 2469 | 355/426 | 0/6 |
| Bonsai 8B | 33.30 | 32.22 | 31.58 | 28.00 | 24.60 | 28.15 | 16.94 | 3386 | 605/717 | 1/6 |
| CoPaw Flash 9B | 23.05 | 29.11 | 22.03 | 35.86 | 24.00 | 22.73 | 12.22 | 4675 | 539/627 | 2/6 |
| Falcon-E 1B | 83.39 | 79.21 | 93.06 | 67.70 | 81.15 | 59.93 | 48.90 | 6438 | 901/1035 | 6/6 |
| Falcon-E 3B | 49.49 | 54.35 | 45.43 | 40.48 | 41.39 | 43.40 | 30.69 | 5908 | 618/795 | 3/6 |
| GPT-OSS 20B | 8.88 | 8.90 | 8.68 | 9.62 | 4.01 | 3.54 | 5.91 | 6182 | 282/369 | 1/6 |
| Gemma 4 31B Q4_K_M | 28.16 | 24.85 | 12.55 | 22.73 | 13.54 | 14.61 | 13.82 | 4096 | 1581/3597 | 1/6 |
| Qwen3 8B NVFP4 | 22.86 | 19.46 | 16.29 | 17.86 | 11.99 | 10.36 | 10.50 | 3475 | 427/663 | 1/6 |
| Qwen4 35B A3B (DFlash2) | 88.22 | 32.96 | 32.31 | 34.08 | 31.12 | 77.38 | 28.11 | 4744 | 309/567 | 3/6 |
| Qwen4 35B A3B (MTP) | 48.54 | 50.42 | 34.05 | 50.70 | 32.31 | 48.51 | 32.00 | 4744 | 644/702 | 3/6 |
| Qwen4 ExUO (DFlash2) | 94.06 | 91.53 | 58.02 | 89.52 | 77.47 | 81.92 | 52.95 | 4744 | 1658/3162 | 2/6 |
| Sophon 4B | 41.68 | 44.21 | 34.85 | 37.04 | 29.75 | 30.31 | 16.61 | 3656 | 309/384 | 0/6 |

## Single prompt without drafting

This separate baseline runs the [first prompt](../ai-benchmark.txt) through `cfllm bench` with a 48-token limit. Cells show median decode tok/s from three matching runs after a warmup. Models without a chat template, including TinyStories, can run here. Hardware files in this directory contain the samples.

| Model | NVIDIA Jetson AGX Thor (CPU) | NVIDIA Jetson AGX Thor (CUDA) |
|---|---:|---:|
| BitNet 2B | — | 48.99 |
| Bonsai 8B | — | 25.66 |
| CoPaw Flash 9B | — | 18.33 |
| Falcon-E 1B | — | 82.57 |
| Falcon-E 3B | — | 48.16 |
| GLM-4.6V Flash | — | 10.48 |
| GLM-4.7 Flash | — | 23.77 |
| GPT-OSS 20B | — | 4.08 |
| Gemma 4 31B Q4_K | — | 3.48 |
| Gemma 4 31B Q4_K_M | — | 7.15 |
| Gemma 4 compact, FFN 16128 | — | 6.47 |
| Inkling 2 Mini SQ15 | — | 1.33 |
| Qwen3 8B NVFP4 | — | 18.47 |
| Qwen4 35B A3B NVFP4 | — | 20.00 |
| Sophon 4B | — | 31.75 |
| TinyStories 260K | 8,363.66 | 2,611.55 |
