# Flash models on a 32 GB machine

**Start with the installed GLM-4.7-Flash Q4_K_M on CPU.** The 19.02 GB
Ollama model layer on the test machine is a GGUF. It needs one more weight
format, Q8_0, plus a new decoder. Use the same decoder for the 18.31 GB
Hugging Face build after adding Q5_K. Make memory planning and packed
projections reusable across the other models below.

This is an implementation checklist. The baseline is CFLLM `093b670` on
Jetson AGX Thor. `pull`, local paths and `inspect` already work. Both GLM
layouts reach the unsupported-architecture error in
[`gateway.c`](../src/gateway.c). The probe measured file layouts.
Generation and peak-memory validation remain open.

## Which files to target

Use **32,000,000,000 bytes** (29.80 GiB) for the whole machine, one
model, one sequence, **8,192 total tokens** and text input. The planning
estimate adds the complete packed file, FP16 attention cache and **4 GB**
for the OS, tokenizer, runtime, workspaces, drivers and temporary buffers.
The 4 GB allowance is a starting assumption. Replace it with actual peak
usage before claiming a fit. The estimates assume one physical weight
copy, bounded prompt tiles and no draft model.

| Candidate and GGUF source | Packed GB | Estimated GB | First missing work |
|---|---:|---:|---|
| GLM-4.7-Flash, local Ollama Q4_K_M | 19.02 | 23.46 | Q8_0, latent attention, routed experts |
| [GLM-4.7-Flash Q4_K_M][glm] | 18.31 | 22.76 | Same decoder plus Q5_K |
| [GLM-4.7-Flash Q5_K_M / Q6_K][quants] | 21.41 / 24.69 | 25.85 / 29.14 | Q6_K file also needs Q8_0. Test Q6 on a quiet machine |
| [GLM-4.7-Flash Q4_K_S / UD-Q4_K_XL][quants] | 17.27 / 17.52 | 21.71 / 21.96 | Q4_K_S includes Q5_K. XL adds five FP16 query matrices |
| [GLM-4.6V-Flash Q4_K_M][vflash] | 6.17 | 10.50 | Dense GLM4 and Q5_0. Add vision separately |
| [Sophon Realtime 4B Flash][s4] | 2.50 | 7.71 | Small Qwen3 text decoder, tied output |
| [Reka Flash 3][r3] and [3.1][r31] | 13.61 each | 18.72 each | Llama grouped-query attention, Q5_0 and Reka chat |
| [Sky-T1-32B-Flash][sky] | 19.85 | 26.00 | Qwen2 dense blocks with Q/K/V biases |
| [CoPaw Flash 9B][copaw] | 5.91 | 10.23 | Qwen3.5 hybrid attention and recurrent state |
| [Micius Flash][micius] | 17.14 | 21.83 | Qwen3.5 with wider, fused projections |
| [Sophon Realtime 32B Flash][s32] | 19.76 | 25.91 | Qwen3-VL text decoder |
| [Salience 1.5 Flash][salience] | 18.70 | 23.51 | Qwen3-VL MoE text decoder |

The secondary targets use Q4_K_M. For conventional grouped-query
attention, the FP16 cache costs `layers × KV heads × (key width + value
width) × 2` bytes per token. For the hybrid models, count full-attention
layers only and add the recurrent state. For GLM-4.7, use the compact
cache calculation in [the memory checklist](#3-enforce-the-budget-and-prove-correctness).

The Sophon conversions contain the text
decoder only. A 6.73 GB [Clef Flash GGUF][clef] is a separate project for
[typed decisions](https://huggingface.co/Cloudflare/clef-flash). It needs
a decision decoder and schema handling. Exclude it from chat estimates.

**Skip GLM-4.7-Flash Q8_0 as a full model.** Its 31.84 GB file plus just
the compact 8K cache exceeds 32 GB. Q8_0 support is still essential for
individual matrices in smaller files. Also skip these complete conversions
after summing all shards of each selected quantization —
[GLM-5.3-Flash IQ1_S](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/main/UD-IQ1_S)
at 93.09 GB, [DeepSeek V4 Flash IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF/tree/main/UD-IQ1_S)
at 82.54 GB and [Qwen3.8 Flash Next IQ1_S](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ1_S)
at 66.38 GB. A small first shard, draft, projector or active expert count
cannot establish the cost of the full checkpoint.

## Milestone 1 — Run the installed GLM-4.7-Flash

Each checkbox is a proposed independently testable change. Keep storage,
validation and scheduling in C, numeric operations in Chapel where
supported, and compile with CFabric.

### 1. Recognize and validate the model

- [ ] Capture two positive fixtures and one negative control from the
  [directory comparison](#directory-comparison). Keep compact metadata,
  tensor descriptors, expected token IDs and hashes in tests. Keep weights
  outside Git. Start with the installed file, then the pinned [Hub file][glm].
- [ ] Extend [GGUF parsing](../src/models/gguf.c) with a shared directory
  of named, read-only views. Check counts, ranks, row strides, expert/head
  axes, alignment, overflow, duplicate names, overlaps, EOF and missing or
  extra language tensors before any device allocation. Retain the mapping
  through the last consumer. Preserve Stories, Gemma and GPT-OSS tests.
- [ ] Resolve a model from metadata **and** tensor shapes in a shared
  loader used by both `inspect` and `run`. Normalize both GLM encodings
  below. Expose the detected family, quantization histogram, missing
  operations and estimated memory per backend. Reject unsupported layouts
  with the first incompatible field or tensor.
- [ ] Add Q8_0 to [row sizing](../src/kernels/ggml.h),
  [CPU unpacking](../src/kernels/ggml.c) and GGUF byte validation.
  One block has 32 signed bytes and an FP16 scale, 34 bytes total.
  Support 192-wide rows and rank-three head/expert slices. Reuse Q4_K
  and Q6_K. Route FP32 norms, biases and router matrices directly.
  Test signed extremes, multiple blocks, truncated rows and odd groups.

### 2. Match GLM text and model math

- [ ] Load byte-level BPE from the GGUF arrays (`gpt2`, pre-tokenizer
  `glm4`, 154,880 tokens and 321,649 merges). Reuse the merge logic in
  [qtoken.c](../src/models/qtoken.c) with model-owned tables, explicit
  ranks and a GLM splitter. Test Chinese, English, whitespace, UTF-8 byte
  fallback, partial pieces and literal special-token strings.
- [ ] Implement the GLM-4.7 user/assistant template and its thinking switch.
  The local file lacks an embedded template. Match a vetted template and
  [stop IDs 154820, 154827 and 154829][config] on both exports. Freeze
  prompt tokens for each mode and keep control tokens out of visible text.
- [ ] Build a scalar block reference from the [model config][config] and
  [reference implementation][ref]. Check a 2,048-wide residual, RMSNorm
  with epsilon 1e-5, pre-norm residual order, the first dense SwiGLU
  block of width 10,240, final norm and a separate 154,880-row output head.
- [ ] Implement multi-head latent attention (MLA). Normalize the 768-wide
  query bottleneck and 512-wide KV latent. Per query head split 192
  nonrotary and 64 rotary channels. Apply the checkpoint's RoPE convention
  with base 1,000,000, a shared rotated key and 20 heads. Check the
  1/16 score scale, causal softmax, 256-wide values and output projection.
  Compare an expanded reference with compact scoring and value reconstruction
  on identical positions before optimizing.
- [ ] Implement layers 1–46 with one shared expert and four selected
  from 64 routed experts, width 1,536. Score in FP32 with sigmoid, add
  `exp_probs_b.bias` for selection only, normalize the four original
  probabilities, multiply by 1.8 and add the shared output. Test ties,
  a bias that changes the winner, and a bias that leaves selection unchanged.
  [Qwen4 routing](../src/models/qroute.h) uses top-eight softmax and would
  change this result.
- [ ] Wire single-turn greedy CPU generation through `run` with `-n`,
  `-q`, `--cpu` and a validated context limit. Reuse synchronous row
  workers, bounded tiles, one scratch row per lane and incremental KV
  updates. Check one-token, multi-tile and split-prompt runs against the
  same checkpoint. Fail on nonfinite data and clean up on every error.

### 3. Enforce the budget and prove correctness

- [ ] Store **one** latent and one rotary key per layer and token. In FP16,
  `47 × (512 + 64) × 2 = 54,144` bytes/token. At 8,192 tokens this is
  0.444 GB, compared with 7.885 GB for expanded FP16 K and V
  (`47 × 20 × (256 + 256) × 2` bytes/token). A first FP32 compact
  reference needs 0.887 GB. Measure numerical drift before enabling FP16.
- [ ] Add a preflight memory estimate and a configurable byte limit.
  Account for the requested prompt plus completion, KV page rounding,
  worker count, tokenizer, logits, activation tiles, staging, driver
  allocations and any other resident jobs. On Thor count shared pages
  once and every physical copy separately. Reject over-budget requests
  before allocating. Never silently truncate context or reduce expert count.
- [ ] Verify prompt IDs, layer outputs, selected expert IDs and weights,
  logits and continued greedy tokens against a trusted runner on the
  **same GGUF**. Compare CPU and CUDA separately. Document tolerances,
  near ties and divergence. Distinct quantizations can produce different
  tokens. Include malformed files, context boundaries, a cancelled run,
  repeated runs and cleanup.
- [ ] Record cold load, first-token latency, prefill and decode rates
  separately, plus peak physical memory and swap activity at 1K, 4K and
  8K. Validate the cap on a constrained setup. Add 32K only after it
  passes the same check. A successful run on an unconstrained Thor
  alone does not prove a 32 GB fit.

## Milestone 2 — Hugging Face and NVIDIA acceleration

- [ ] Add Q5_K (176 bytes per 256 weights) for the Hub Q4_K_M file.
  Its 92 Q5_K tensors are the shared expert gate and up projections.
  Test the other mixed quantizations individually. FP16 matrix execution
  unlocks UD-Q4_K_XL. Add a pinned shortcut and digest to
  [pull.c](../src/pull.c) only after an end-to-end pass. Keep direct URL,
  GitHub, Hub and local-path handling shared.
- [ ] Add Q8_0 and Q5_K CUDA projections beside
  [ggproject.c](../src/kernels/cuda/ggproject.c). Reuse the packed
  Q4_K/Q6_K paths. Check the in-progress common linear backend before
  adding another cache. Use checked per-head and per-expert views,
  bounded transfers and FP32 accumulation.
- [ ] Port MLA append and attention, partial RoPE, RMSNorm, router,
  expert dispatch, SwiGLU, weighted reductions, residuals and vocabulary
  selection. Reuse [Gemma's CUDA scheduling](../src/kernels/cuda/gemma4.inc)
  for stream ownership and launch lifetimes. Avoid a full host and device
  weight copy on unified memory. Measure waits and transfers per token.
- [ ] Add opt-in real-model and CUDA parity targets, model-free
  fixtures to `make check`, and update the parallelism audit. Exercise
  partial prompt tiles, repeated expert IDs, full-vocabulary selection
  and explicit failure on unavailable devices.

## Milestone 3 — Reuse across other Flash models

- [ ] **Dense grouped-query attention.** Support variable dimensions, Q/K
  normalization, optional biases, tied and separate heads, scaled causal
  attention and configurable RoPE. Start with Sophon 4B's 36 layers
  and Sky-T1's 64. Neither needs a new weight encoding. Use each model's
  tokenizer, template and stop rules.
- [ ] **GLM-4.6V-Flash text and Reka.** Add Q5_0 (22 bytes per 32 weights)
  for down projections whose widths 13,696 and 19,648 are not divisible
  by 256. [GLM-4.6V][vconfig] has 40 layers, 32 query and two KV heads,
  Q/K/V biases, partial RoPE, pre/post norms and fused gate/up weights.
  Reka needs 96-wide heads, the `dbrx` tokenizer profile, separate
  chat formatting and the correct rotary settings per revision.
- [ ] **CoPaw and Micius.** Add Qwen3.5 Gated DeltaNet state, convolution
  history, gated full attention every fourth layer and both separate and
  fused input layouts. Check state reset and continuation across tiles.
  The estimates above include FP32 recurrent state and convolution history.
- [ ] **Qwen3-VL text.** Implement the text position handling for Sophon
  32B and the 8-of-128 expert path for Salience. Validate per-model
  weighting and templates independently of GLM.
- [ ] **Optional vision.** Start with GLM-4.6V's matching 1.79 GB F16
  projector, image preprocessing, patch encoder, merging, placeholder
  expansion and multi-axis rotary positions. Include image tokens and
  peak encoder workspace in the budget. Reject images on text-only paths.
- [ ] **Optional serving.** Add TOML profiles, sampling, streamed chat,
  tool and reasoning boundaries, private sequence state, prefix reuse,
  cancellation and memory-based concurrency limits. Gate speculative
  decoding, additional backends and training on separate parity tests.

## Directory comparison

A throwaway CFabric probe called `gguf_header`, `gguf_tensor` and
`gguf_bytes` on 17 Flash files and two controls. It read only the first
8–16 MiB of each remote GGUF and used the complete local Ollama and
TinyStories files. The computed padded tensor totals agreed with the 19
file lengths. This checks layout arithmetic only. The remote payloads were
neither downloaded in full nor run.

| Mechanism | Layer | Files involved | Estimated extra lines for identification only | Measured GLM-4.7 coverage |
|---|---|---|---:|---|
| Match `glm4moelite` alone | CLI | `gateway.c` | 5–10 | 1/7, misses all Hub files |
| Accept both architecture strings | CLI | `gateway.c` | 5–15 | 7/7, also accepts DeepSeek Coder V2 Lite |
| Validate family metadata and named shapes | Loader | `gguf.c`, new GLM binding | 100–250 | 7/7, zero false matches across 12 other files |

**Choose loader validation.** Can this file supply all named tensors with
the expected axes, quantization and tokenizer for this decoder? All seven
positive directories have 844 matching names and shapes. A synthetic
transpose of `blk.1.attn_k_b.weight` from `[192,512,20]` to `[512,192,20]`
preserves the element count and defeats a count-only check. The shape
comparison rejects it. A model name or file suffix is insufficient.

| Fixture | Layout class | Files | Smallest file | Existing coverage |
|---|---|---:|---:|---|
| Installed GLM-4.7-Flash | `glm4moelite` | 1 | 19.02 GB | Generic inspection |
| Hub GLM-4.7-Flash | `deepseek2` | 6 | 17.27 GB | Generic inspection |
| GLM-4.6V-Flash | `glm4` | 1 | 6.17 GB | Generic inspection |
| Reka 3 / 3.1 | `llama` | 2 | 13.61 GB | TinyStories covers a different shape |
| Sophon 4B / 32B, Sky-T1, Salience | `qwen3`, `qwen3vl`, `qwen2`, `qwen3vlmoe` | 4 | 2.50 GB | No matching GGUF execution test |
| CoPaw / Micius | `qwen35` | 2 | 5.91 GB | No matching GGUF execution test |
| Clef | `clef` | 1 | 6.73 GB | No matching decision head |
| [DeepSeek Coder V2 Lite][control] / TinyStories | `deepseek2` / `llama` | 2 | 1.19 MB | Negative control / `make check-gguf` |

The local export reports 20 KV heads, ordinary K/V lengths 256/256 and
MLA lengths 576/512. The Hub files report one KV head and swap those
length pairs. Normalize these exact conventions against the actual split
K/V projection shapes. All seven use 20 query heads. The local file has 235
Q8_0 tensors. The Hub Q4_K_M has 141 Q8_0 and 92 Q5_K tensors. The
local manifest identifies the model layer by SHA-256
`9eba2761cf0b88b8bc11a065a7b5b47f1b13ce820e8e492cb1010b450f9ec950`.

For the 17 Flash files, FP32 plus Q4_K/Q6_K covers the storage types of
3 files. Adding Q8_0 raises that to 6, Q5_K to 12, Q5_0 to 15, FP16 to
16 and BF16 to 17. Each count is cumulative. Decoder and template support
are separate. The largest directory plus metadata was Micius at 10,989,317
bytes. Five warm reads on the shared Thor took 17.25 ms median
(13.53–27.88 ms), including per-tensor diagnostic formatting. This timing
excludes payload reads and inference.

To reproduce the first failure without a network request on this Thor,
read only the model layer from the local Ollama store.

```sh
store=${OLLAMA_MODELS:-/usr/share/ollama/.ollama/models}
manifest="$store/manifests/registry.ollama.ai/library/glm-4.7-flash/latest"
digest=$(jq -er '.layers[] | select(.mediaType == "application/vnd.ollama.image.model") | .digest' "$manifest")
model="$store/blobs/sha256-${digest#sha256:}"
./cfllm inspect "$model"
./cfllm --cpu -n 8 run "$model" 'What is 2+2? Answer with one digit.'
```

The first acceptance test is a visible `4` followed by a clean stop in
thinking-disabled mode. Extend the token budget if the selected reference
template emits additional control tokens. Compare a longer continuation
before declaring the decoder ready.

[config]: https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/config.json
[ref]: https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm4_moe_lite/modeling_glm4_moe_lite.py
[vconfig]: https://huggingface.co/zai-org/GLM-4.6V-Flash/blob/main/config.json
[quants]: https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/tree/0d32489ecb9db6d2a4fc93bd27ef01519f95474d
[s32]: https://huggingface.co/Xylolabs/Sophon-Realtime-32B-Flash-GGUF/blob/b930bf05f8edc2590def3832f18a37b6a6282857/Sophon-Realtime-32B-Flash-Q4_K_M.gguf
[s4]: https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF/blob/baf989385031c4fb4d0d7abb0a74465447cd56d7/Sophon-Realtime-4B-Flash-Q4_K_M.gguf
[r3]: https://huggingface.co/bartowski/RekaAI_reka-flash-3-GGUF/blob/02951df8711b30e85faaa672a4ec4c3c3c6c0e37/RekaAI_reka-flash-3-Q4_K_M.gguf
[r31]: https://huggingface.co/bartowski/RekaAI_reka-flash-3.1-GGUF/blob/763a6913e3e9851b58a8a019f3b50f2f2c559b07/RekaAI_reka-flash-3.1-Q4_K_M.gguf
[sky]: https://huggingface.co/bartowski/Sky-T1-32B-Flash-GGUF/blob/e79cdba26f7426e62952450066f5709e05cae36a/Sky-T1-32B-Flash-Q4_K_M.gguf
[copaw]: https://huggingface.co/bartowski/agentscope-ai_CoPaw-Flash-9B-GGUF/blob/347aa7b9575ddcb8773381c9604d7b5327e42121/agentscope-ai_CoPaw-Flash-9B-Q4_K_M.gguf
[salience]: https://huggingface.co/bartowski/vectionlabs_Salience-1.5-Flash-GGUF/blob/97714dda410dc7fd57be7528dce710d610cf7d22/vectionlabs_Salience-1.5-Flash-Q4_K_M.gguf
[micius]: https://huggingface.co/bartowski/zhiman-ai_Micius-Flash-GGUF/blob/cfdbb77fdb9356a0cfed773609b6e243411995bc/zhiman-ai_Micius-Flash-Q4_K_M.gguf
[control]: https://huggingface.co/bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF/blob/8f248fa2072348f77a8bc37754e470de1f61866e/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf
[clef]: https://huggingface.co/ggml-org/Clef-Flash-GGUF/blob/c3d925454595d792d5333da8b35f3c09911f7568/Clef-Flash-Q4_K_M.gguf
[vflash]: https://huggingface.co/unsloth/GLM-4.6V-Flash-GGUF/blob/c78a0727cb5ee489db2f218a212f613943023ee8/GLM-4.6V-Flash-Q4_K_M.gguf
[glm]: https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/blob/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf
