# Flash models on a 32 GB machine

[Build CFLLM](getting-started.md#build-cfllm) and choose a GGUF.
The [32 GB estimates](#which-files-to-target) assume one sequence and
8,192 total tokens. Measure actual memory on your machine, especially
when increasing [server workers](#server-and-images).

The GLM-4.7-Flash shortcut downloads 18.31 GB on first use, verifies
SHA-256 and caches the file under `build/models`. Try `sophon:4b` for a
smaller download. See [implementation coverage](#implementation-and-coverage),
[matched Thor results](#matched-thor-measurements) and [reproduction commands](#reproduce-the-checks)
for tested configurations.

```sh
make -j4 cfllm
./cfllm inspect glm-4.7-flash
./cfllm --cuda --no-think -n 40 run glm-4.7-flash 'List the integers from 1 to 50, separated by commas. No other words.'
./cfllm --cpu -n 8 run sophon:4b 'What is 2+2? Answer with one digit.'
```

`-n` limits the number of generated tokens, including reasoning. Generation
can stop earlier. `-c` limits prompt plus completion, with an 8,192-token
default for a direct Flash run. `-q` suppresses timing output. GLM-4.7
defaults to thinking disabled. Use `--think` with a longer completion
budget to generate reasoning. The CLI prints ordinary decoded pieces.
Reka can emit literal reasoning tags even with thinking disabled.
Allow a larger output budget for Reka. A greedy Reka 3.1 run used over
700 tokens to answer a one-digit arithmetic question. Use `-n 2048` or
set the chat request's `max_tokens` accordingly. The CLI and chat server
stop at the first Reka `<sep>` turn marker even across token boundaries.

Pass a local GGUF, direct HTTP(S) URL or a GitHub file link in place of
the shortcut. The Hub syntax selects a file, with an optional pinned
revision following the repository name.

```sh
file=$(./cfllm pull unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d GLM-4.7-Flash-Q4_K_M.gguf)
./cfllm --cuda -n 32 run "$file" 'Count from 1 to 5 using commas.'
```

The loader checks the architecture, tokenizer, dimensions, quantization,
named tensors and file boundaries. An arbitrary GGUF can be downloaded
and inspected. Execution requires a supported layout. The text decoders
use PCRE2 for byte-level BPE. Gemma 3 uses scored SentencePiece BPE
or ranked UTF-8 merges. `inspect` shows the tokenizer and selected chat
format. CFLLM recognizes built-in control markers without executing
Jinja from the GGUF. Unknown templates use the model family default.

On Linux, direct Flash files select CUDA, then the [Radeon HIP plugin](gpu.md),
then CPU. Override this with `--cuda`, `--hip` or `--cpu`. CUDA estimates
the weight copy and worker cache sizes before loading. It switches to
staged projections if they exceed free VRAM. Gemma 3 uses staged GPU
projections and computes its alternating local and global attention on
the host.

## Qwen3.5 on Apple silicon

Plain `make` builds the Flash Metal plugin and its Chapel shaders.
For installed Ollama models, link the local GGUF once. Each link target
reads the manifest with `jq` and uses `OLLAMA_MODELS` or `~/.ollama/models`.
The Ollama service can stay stopped.

```sh
make
make link-tev1       # tev1:latest
make link-ornith     # ornith:9b
./cfllm chat etc/tev1.toml
./cfllm chat etc/ornith.toml
```

For short replies keep a chat open or start `./cfllm etc/tev1.toml`.
The Tev1 server warms up before listening on port 8183. This moves the
first weight reads out of the first request. Use `--no-warmup` to skip it.
Use `chat --json --timings` to measure prompt and wall time per turn.
Run `python3 tools/bench-tev1.py` to measure server startup separately
from the first visible digit and full response time for seven questions.

Automatic selection supports the 32-layer Qwen3.5 4B and 9B layouts
with Q8_0, Q4_K and Q6_K matrices. Tev1 reuses the embedding as its
output projection. Other layouts fall back to CPU. Pass `--metal` to
require Metal or `--cpu` to use the reference decoder. The plugin
reads the packed GGUF directly. Chapel generates the convolution, state
reductions, recurrent update and SwiGLU. The recurrent kernels require
CFabric's Chapel Metal thread argument support (`2896fca1f` or later).
After updating the sibling checkout, run `make -C ../cfabric cfabric`
and `make` to regenerate the shaders.

Each SIMD lane carries four state values through the prompt batch.
The Chapel helpers operate on lane-local arrays and the SIMD group
combines their partial sums. Only live state, checkpoints and rollback
rows need a persistent recurrent matrix. A shared Metal workspace keeps
the recurrent state, attention keys and values on the GPU. Each batch
runs all 32 layers in one command buffer. For single-token decoding with
at least 512 cached tokens, four threadgroups scan each attention head.
A second kernel combines their softmax sums at a common maximum and
applies the output gate in the same command buffer. If the workspace cannot fit
a single Metal buffer, the decoder stages the state and uses CPU attention.
Up to 24 prompt positions share a pass over each matrix in the shared
Metal workspace. Packed projections use 64 threads per threadgroup.
Starting at five positions for Q4_K and Q6_K, or thirteen for Q8_0,
each SIMD group multiplies sixteen rows by blocks of eight tokens using
FP32 matrix instructions. For five to seven positions, Metal reserves
space for eight input rows and stores only the requested outputs.
Host staging still uses up to eight positions.
Greedy sessions reduce each block of 256 vocabulary scores to its
maximum and first matching index in the same Metal submission. The
host compares 970 pairs per prediction, retaining the lowest token ID
on ties and rejecting nonfinite scores. Sampling, guided generation
and output adapters still receive all logits.

For smaller batches each SIMD group shares inputs across four rows,
except for Q6_K with one or two tokens, which uses two rows. With three
or four tokens, Q6_K transposes activations in registers to accumulate
all tokens together. Q4_K decode shares scaled activations and
their sums across all four rows. A batch can cross the end of chat history and keep
that intermediate state for the next turn. Verification keeps four
intermediate states for rollback.

Each Metal worker can retain one additional recurrent checkpoint (50.25 MiB)
after the leading system or developer messages and first user-role marker.
With no instructions, this covers just the three fixed user-role tokens.
The checkpoint stops before the user's message content.
It is included in the memory estimate and skipped when the budget is tight.
Only matching token prefixes can use the checkpoint. A changed question
can reuse the instructions while an exact repeat can reuse the full prompt.

When the budget permits, each Metal worker reserves another 50.25 MiB
for a shared prefix inside user text or a raw prompt. With at least 48
tokens after the system prefix, the first pass saves a checkpoint 24
tokens before the end. When requests diverge after at least eight shared
tokens beyond the system prefix, the worker can move this checkpoint
to the observed boundary. Reuse requires matching every preceding token.
Run `python3 tests/flash-prefix.py etc/tev1.toml` to check reuse and resets.

After a greedy text reply reaches a model stop token, the same Metal worker
can stream the recorded token IDs for an identical prompt with zero GPU
submissions. It keeps the live state at the end of the reply and applies
the new output limit during replay. Truncated generations do not populate
this reply cache. Guided requests require fresh logits.
Run `python3 tests/flash-replay.py etc/tev1.toml` to check the submission count.

On the first plain sampled request, a Metal worker with enough budget
can allocate 970 KiB to retain the last prompt's vocabulary scores.
An identical sampled prompt reuses these scores and the prompt checkpoint.
The sampler applies the new seed, temperature, top-k and top-p settings.
Generated tokens still run through the model. Changing the prompt, using
an adapter or enabling constrained output invalidates the cached scores.
Run `python3 tests/flash-resample.py etc/tev1.toml` to compare seeded replies.
Run `python3 tests/flash-system-cache.py etc/tev1.toml` or substitute
`etc/ornith.toml` to compare cached and uncached requests.

Run `make check-flash-metal MODEL=build/models/tev1.gguf` or substitute
`build/models/ornith.gguf` to compare logits with the CPU and exercise
speculative rollback. Run `python3 tests/prompt-reuse.py --metal -c 128
build/models/tev1.gguf` to check streaming and cached continuations.

## Server and images

```sh
./cfllm etc/glm-flash.toml
# In another terminal
curl http://127.0.0.1:8183/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"flash","messages":[{"role":"user","content":"What is 2+2?"}],"temperature":0,"max_tokens":32,"stream":true}'
```

The [GLM profile](../etc/glm-flash.toml) and
[Sophon profile](../etc/sophon-flash.toml) accept a shortcut or a path
relative to the TOML file. The server supports text and chat completions,
SSE, usage, sampling, JSON schemas and function calls. A worker owns
its own cache, launch graph, cancellation checks and prefix history.
Use `-j` to change worker count. Each additional worker costs a full
context cache and workspace. Recurrent models can continue a prefix
but reset their state when a request would require rolling back.

A local GGUF can replace the profile in the server command. The direct
server listens on port 8187 with one worker. For example, these commands
start two workers with the staged projection scheduler.

```sh
./cfllm --hip -j 2 etc/gpu/gemma3.toml
CFLLM_CUDA_STAGED=1 ./cfllm --cuda -j 2 etc/gpu/llama3.toml
```

With multiple workers and enough spare memory, HIP and staged CUDA
continuously group matching matrix or feed-forward operations from
active requests. The scheduler uses up to 32 rows and 8 MiB of shared
scratch space. Sampling, tool schemas, stream delivery and cancellation
remain request-local. Full CUDA retains per-worker launch graphs.

CPU, HIP and CUDA workers can reuse one shared prompt prefix of up to
256 tokens or 64 MiB, subject to the model memory budget. Each worker
compares exact token IDs and takes the longer of its own match and the
shared match. On an exact repeat of its last greedy text prompt, a
worker can reuse the first prediction with the full prompt KV. The
server reports zero new prompt tokens and decodes each subsequent
token normally. Sampling, guided generation and partial matches replay
at least the final prompt position for fresh logits. Recurrent state
and image prompts are excluded from both shared caching and prediction
reuse.

For a single still image, use the direct GLM-4.6V CLI on CUDA SM 80 or
newer with GdkPixbuf 2 installed. The projector is a separate 1.79 GB
download and accepts a local file or URL as well.

```sh
./cfllm --cuda --image photo.jpg --mmproj glm-4.6v-flash:mmproj \
  -n 80 run glm-4.6v-flash 'What is in this image?'
```

Inputs up to 16 megapixels are resized to a fixed 336 by 336 RGB grid.
Non-square images are stretched. The 24-layer encoder merges four patches
per embedding and adds 144 visual positions plus two delimiters to the
prompt. Greedy and sampled generation can draft from the text after the image.
The verifier uses the same rotary positions as ordinary generation and
keeps all 144 image rows in the cache. The estimate charges the
projector and a further 256 MiB for image processing. Video,
arbitrary aspect ratios, image requests over
HTTP and image input on other profiles remain unsupported.

## Which files to target

Use **32,000,000,000 bytes** (29.80 GiB) for the whole machine, one
model, one sequence, **8,192 total tokens** and text input. The planning
estimate adds the complete packed file, FP16 attention cache and **4 GB**
for the OS, tokenizer, runtime, workspaces, drivers and temporary buffers.
The 4 GB allowance is a starting assumption. Replace it with actual peak
usage before claiming a fit. The estimates assume one physical weight
copy, bounded prompt tiles and no draft model.

| Candidate and GGUF source | Packed GB | Estimated GB | Decoder or verification status |
|---|---:|---:|---|
| GLM-4.7-Flash, local Ollama Q4_K_M | 19.02 | 23.46 | CPU and CUDA, Ollama model layer |
| [GLM-4.7-Flash Q4_K_M][glm] | 18.31 | 22.76 | `glm-4.7-flash`, CPU and CUDA |
| [GLM-4.7-Flash Q5_K_M / Q6_K][quants] | 21.41 / 24.69 | 25.85 / 29.14 | Directory checks only |
| [GLM-4.7-Flash Q4_K_S / UD-Q4_K_XL][quants] | 17.27 / 17.52 | 21.71 / 21.96 | Directory checks only |
| [GLM-4.6V-Flash Q4_K_M][vflash] | 6.17 | 10.50 | `glm-4.6v-flash`, CUDA text and image tests |
| [Sophon Realtime 4B Flash][s4] | 2.50 | 7.71 | `sophon:4b`, CPU and CUDA |
| [Reka Flash 3][r3] and [3.1][r31] | 13.61 each | 18.72 each | `reka-flash:3` CUDA reasoning smoke test, `reka-flash:3.1` CUDA arithmetic answer |
| [Sky-T1-32B-Flash][sky] | 19.85 | 26.00 | `sky-t1-flash:32b`, CUDA text test |
| [CoPaw Flash 9B][copaw] | 5.91 | 10.23 | `copaw-flash:9b`, CUDA text test |
| [Micius Flash][micius] | 17.14 | 21.83 | `micius-flash`, CUDA fused Qwen3.5 test |
| [Sophon Realtime 32B Flash][s32] | 19.76 | 25.91 | `sophon:32b`, CUDA Qwen3-VL text test |
| [Salience 1.5 Flash][salience] | 18.70 | 23.51 | `salience-flash`, CUDA Qwen3-VL MoE test |

The secondary targets use Q4_K_M. For conventional grouped-query
attention, the FP16 cache costs `layers × KV heads × (key width + value
width) × 2` bytes per token. For the hybrid models, count full-attention
layers only and add the recurrent state. The estimates above cover
ordinary decoding. If the remaining budget permits it, lookup adds
three recurrent snapshots per worker (158,072,832 bytes for CoPaw
or 470,679,552 bytes for Micius). For GLM-4.7, use the compact
cache calculation in [implementation and coverage](#implementation-and-coverage).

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

## Implementation and coverage

[Automatic speculative decoding](gpu.md#automatic-speculative-decoding)
uses the same model and packed weights as ordinary generation. Four
causal rows can share each dense projection. CUDA uses specialized
Q1_0, I2_S, Q4_K, Q5_K, Q6_K and Q8_0 kernels and a shared unpack for other
supported formats. CPU and staged execution can verify with a bounded
host buffer. With insufficient scratch they keep single-token decoding.

CPU prompt and verification tiles share unpacked weights over four
positions. Only the positions that need predictions use the output head.
Run `make check-flash-cpu` for the synthetic checks. For a cached model use
`./build/flash-parity-test --cpu FILE.gguf` to compare with serial
evaluation, including state after a rejected draft.

With a private `--cpu --learn etc/sophon-flash.toml` worker on Thor, an
initial 29-token list took 11.3 seconds. Two repeats took 4.3 and 4.8
seconds with learning, against 6.6 and 6.8 seconds with `--no-learn`.
All returned the same numbers. The [worker test](../tests/worker-learn.py)
also checks a changed prompt, truncation and sampled requests.

For each Qwen3.5 recurrent layer, the verifier rotates through four
copies of the convolution history and DeltaNet state. The fourth row
can overwrite the starting state because verification always commits
at least the confirmed input. After a mismatch the decoder selects the
last valid state and shortens the attention cache to the same prefix.
No replay is needed. If the snapshots do not fit, the model can still
run one token at a time.

- [GGUF bindings](../src/models/flash.c) validate dimensions and disjoint
  mapped views before device allocation. [CPU](../src/kernels/ggml.c)
  and [CUDA](../src/kernels/cuda/flash.inc) paths consume F32, F16, BF16,
  Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, Q1_0 and model-specific I2_S. Weight storage stays packed. Thor
  reads the mapped file through unified addressing. Devices without
  host page table access use an uploaded device copy, so also check
  available VRAM and host file cache pressure.
- [GLM-4.7](../src/models/fdecode.c) uses a compact FP16 cache of one
  512-channel latent and one 64-channel rotary key per layer, or
  `47 × 576 × 2 = 54,144` bytes per position. This takes 443,547,648
  bytes at 8K. Each query head projects 192 non-rotary channels into
  latent space and shares a softmax with its 64 rotary channels. The
  first layer is dense. Later layers use four of 64 experts and one
  shared expert. Bias affects only top-four selection. The resulting
  sigmoid scores are normalized and scaled by 1.8. See the [config][config]
  and [reference model][ref].
- [Bonsai 8B](models.md#run-a-low-bit-model) uses a Qwen3 decoder with
  151,669 entries, 4× YaRN scaling and a 16,384-token original context.
  BitNet 2B adds attention and FFN subnormalization and squared ReLU.
  Falcon-E 1B and 3B use Llama blocks and Falcon-E BPE. All three ternary
  models quantize each activation vector to signed 8-bit values before
  projecting it against packed I2_S weights.
- Other dense Qwen2 and Qwen3 GGUF files can have tied or separate output
  weights. The metadata selects up to 64 layers, width 6,144, FFN width
  27,648, 64 query heads and 16 KV heads of 64 or 128 channels. These
  are full-attention models with unscaled RoPE, Qwen2 BPE and 151,936
  or 152,064 vocabulary entries. See the [GPU profile](../etc/gpu/qwen3-gguf.toml).
  HIP and staged CUDA execute matrix projections with host attention.
- [Llama 3](../etc/gpu/llama3.toml) accepts dense 128,256-token
  Llama BPE exports with adjacent rotary pairs, optional frequency factors
  and a tied or separate output head. It recognizes header and ChatML
  formats. The decoder allows up to 80 layers and 8,192 hidden channels.
- [Qwen3 MoE](../etc/gpu/qwen3-moe.toml) accepts up to 96 layers,
  4,096 hidden channels, and 128 experts with top-eight routing. Use
  a single file with separate gate, up and down expert banks. Larger
  files need an appropriate `memory_bytes` setting and sufficient RAM.
- [Gemma 3](../etc/gpu/gemma3.toml) handles text layouts with 18, 26,
  34, 48 or 62 layers, per-head Q/K normalization and separate GELU
  gate and up projections. It folds system instructions into the user
  turn. The image projector is specific to GLM-4.6V.
- The same decoder supports dense grouped-query attention, GLM-4.6V
  partial rotary positions and post-normalization, Qwen3-VL text and
  top-eight routing, and the separate and fused Qwen3.5 recurrent
  projection layouts. [Chat formatting](../src/models/ftoken.c) and
  stop rules are model specific.
- `--memory-bytes` changes the default 32,000,000,000-byte preflight
  limit. The calculation charges the complete GGUF, all requested cache
  capacity and a fixed reserve. It cannot measure other jobs, driver
  accounting or current free physical memory. Leave headroom and measure
  on the deployment machine. The CLI allocates only the cache required
  by this prompt and completion. The server allocates the full cap.

## GLM-4.7 performance on Jetson AGX Thor

### Prompt lookup, prefix hits and long attention

With a compatible GLM-4.7 GGUF, full CUDA can verify up to three
proposals alongside the last confirmed token. It uses only token
history from the current request. The model scores each position with
its own causal limit. A mismatch keeps the target's correction and
discards later KV positions. With fewer than two matched proposals,
the decoder takes at least eight ordinary steps before trying again.
It also compares the cost per committed token with recent ordinary
steps. A slow tile can pause lookup for 8, 16 or 48 steps within the
request. The first costly full match gets another chance to allow for
CUDA graph setup.
For temperature sampling, the verifier applies the same target sampler
and seed as ordinary decoding. It stops drawing after the correction
so a rejected suffix leaves the random sequence intact. Constrained
output uses ordinary decoding.

To see matches, elapsed time including sampling in `verify_ms` and
the number of ordinary steps in `backoff`, run

```sh
CFLLM_FLASH_TRACE=1 ./cfllm --cuda --no-think -n 40 run glm-4.7-flash \
    'List the integers from 1 to 50, separated by commas. No other words.'
```

Set `CFLLM_FLASH_NO_DRAFT=1` to compare single-token generation.
Lookup helps regular lists and repeated text. When a guess misses,
the decoder discards the work on later rows in that tile. Even with no
proposals, the fused Q4_K expert kernel shares input loads between gate
and up rows and computes the activation in the same warp.

Above 512 visible positions, every warp shares the latent cache between
two query heads. The scan uses 32 spans per head. Changing the span
count changes the order of floating-point sums and can affect close
rankings. At a fixed span count, the paired and single-head kernels
produced identical partial sums at 513, 2,047 and 8,192 positions.
The CUDA test also checks the normalized values against the earlier
16-span schedule. See the [parallelism audit](parallelism.md#flash-gguf).

#### Measuring a prefix hit

For an exact greedy repeat, the worker can return the first prediction
without submitting a new forward pass. Outside the Metal reply cache,
later tokens still go through the target. Launch `./cfllm etc/glm-flash.toml`, then run

```sh
python3 tools/bench-flash.py --server-port 8183 --contexts 24 --tokens 1 --fill --repeat 8
python3 tools/bench-flash.py --server-port 8183 --contexts 63 --tokens 40 --fill --repeat 4
python3 tools/bench-flash.py --server-port 8183 --contexts 8192 --tokens 40 --fill --repeat 4
```

The first two commands use the same 23-token prompt. The context
argument sets the total prompt and output budget on the existing
server. Use `elapsed_ms` for one-token HTTP latency. With one output
token, `decode_tokens` is zero. In a 40-token completion the separate
decode rate covers 39 predictions. The benchmark checks the generated
text and token count across repeats.

#### Matched Thor measurements

These runs compare `eca6248` with the GLM changes through `6649430`
on the pinned Q4_K_M. Both builds used the user role fix from
`6649430` so they saw the same prompt IDs. Each CLI trial generated
40 greedy tokens. Output bytes matched across builds for each case.
The table gives median decode rates for the first three trials per
build with no other GPU compute process detected at roughly 190 ms
intervals. Each trial excludes loading, prefill and token one.

| Prompt | Before (tok/s) | After (tok/s) | Matched proposals per reply |
|---|---:|---:|---:|
| Integer list, 23 input tokens | 41.14 | 49.49 | 12 of 12 |
| Integer list, 8,152 input tokens | 22.06 | 30.75 | 8 of 9 |
| Explanation of sky colors | 41.20 | 43.07 | None proposed |

For the long comparison, test builds restored the same first 8,151
KV positions from the optimized run and processed the last prompt
token again. A separate server run filled all 8,152 positions under
a 32,000,000,000-byte cap with swap disabled. Prompt processing took
217.28 seconds including saving the test fixture, with other GPU jobs
active. Three exact repeats decoded at a median 27.04 tok/s.

For seven exact one-token repeats on one worker, median loopback HTTP
latency fell from 26.26 to 0.18 ms. The worker reused the first
prediction. A fresh CLI process still took about 1.03 seconds to
produce the first list token including model load on both builds.
On the sky question, lookup never ran and the timing ranges overlapped.
Use this prompt to check the ordinary generation path

```sh
./cfllm --cuda --no-think -n 40 run glm-4.7-flash \
    'Explain in simple terms why the sky appears blue during the day and red at sunset.'
```

#### Why Qwen4 decodes predictable text faster

On Thor at `e2ffc4a`, one CUDA worker served each profile in turn at
temperature zero. The two chat requests used the list and sky questions
above with 40 output tokens. The four-token raw completion prompt
`def fibonacci(n):` used 48 output tokens. The table shows median
server decode tokens/s over three runs after warmup, excluding runs
with detected GPU overlap. Prefill and HTTP delivery are excluded.

| Model and prompt | Target only | With drafting | Accepted guesses | Verification passes |
|---|---:|---:|---:|---:|
| GLM list | 43.51 | 49.82 | 12 / 12 | 4 |
| Qwen4 list | 34.50 | 149.07 | 34 / 34 | 5 |
| GLM sky | 43.44 | 42.56 | None proposed | 0 |
| Qwen4 sky | 34.66 | 52.79 | 22 / 101 | 16 |
| Qwen4 Fibonacci | 34.50 | 134.23 | 40 / 45 | 7 |

Within each model, switching drafting on or off produced identical
text for these requests. GLM used `CFLLM_FLASH_NO_DRAFT=1` for the
target alone. [Qwen4 Exuo](../etc/qwen4-exuo.toml) used `--no-dflash`
or `--dflash`, retaining BF16 Tensor Core projections and approximate
82% expert routing in both runs. These can affect output. The models
have different tokenizers and chat templates. For example, the list
took 23 input tokens on GLM and 42 on Qwen4. The Exuo target and
draft payloads together exceed 43 GB, outside the GLM memory budget.

On the list, GLM verified 16 predictions in four passes and computed
the other 23 one at a time. Qwen4's trained DFlash2 model proposed
enough tokens for its eight-row verifier to deliver all 39 in five
passes. In the median Qwen4 trial, drafting took 24.5 ms and
verification took 237.1 ms in total.

With the timing trace in `3eee130`, 12 GLM four-row passes across
three fresh CLI list runs took a median 57.73 ms per pass. Even if
every pass produced four tokens, that cost implies about 69 tok/s
before drafting overhead. At 120 tok/s the complete budget would be
33.33 ms per four tokens. Improving proposal coverage alone would
still leave substantial work in target verification.

### Earlier four-position CUDA prefill and faster decode

The short-prompt test uses the pinned Q4_K_M file, an 8,192-token limit,
23 prompt tokens and 40 greedy output tokens. Each trial starts a fresh
CLI process with the file in the OS cache. First-token time includes
load. The table gives medians of three trials per build. We checked
for other GPU compute processes about every 280 ms and excluded trials
with detected overlap. The generated bytes matched across builds.

| Revision | Load (s) | First token (s) | Prefill tokens/s | Decode tokens/s |
|---|---:|---:|---:|---:|
| `29b3ff5` | 1.558 | 2.306 | 30.74 | 30.23 |
| `4b27f21` | 0.638 | 1.012 | 61.36 | 41.57 |

The alternating decode trials measured 30.23, 29.57 and 30.28 tokens/s
before the changes and 41.92, 41.44 and 41.57 tokens/s after them.
To compare two binaries, run

```sh
python3 tools/bench-flash.py --contexts 8192 --repeat 3 --compare /path/to/old/cfllm
```

Check for competing GPU processes separately. The benchmark reports
all trials, including any that overlap another job.

On Thor, up to eight threads fault in the mapped GGUF pages. During
prefill four positions share each dense weight load and route to experts
independently. These builds used the single-position path for the
last prompt position and each generated token. Further changes pair adjacent Q4_K output
rows, unroll Q8 head projections and load four cached FP16 channels at
once. A synthetic 8K attention scan over 16 spans fell from 344 to
246 microseconds before merging. All these paths retain FP32 dot products.

### Earlier full 8K context and prefix reuse

With a 32,000,000,000-byte memory cap and swap disabled, a CLI run at
`631f2c5` took 307.42 seconds to first token and decoded at 8.61 tokens/s.
A single-worker server using the paired Q4_K kernel from `3e08c63`
processed the same 8,152-token prompt in 351.90 seconds and decoded at
11.36 tokens/s. Other GPU jobs overlapped both fills. Three repeats on
the server with no detected overlap reused 8,151 tokens and generated
the same 40 tokens each time. Median prompt time was 47.1 ms, median
decode was 21.76 tokens/s and median total request time was 1.86 seconds.
The server counts the first prediction in prompt time and the next
39 in decode. Load, prefix reuse and the number of visible cache
positions all affect these measurements.

In an earlier 23-token prompt test, a fresh server took 1.35 seconds
to generate 40 tokens. Three repeats reused 22 tokens and took 0.96 s
median for the entire response, including 24.2 ms to process the last
prompt token. Current builds also reuse the final greedy prediction.

### Earlier projection and CUDA graph measurements

On the same pinned Q4_K_M, five alternating CUDA trials compared
`865da3e` with `40c2021` using the 23-token list prompt above. Every
trial produced the same 40 generated tokens. These are measurements on
a shared machine with changing load and filesystem cache state.

| Build | Decode tokens/s in run order | Median decode | Median prefill |
|---|---|---:|---:|
| Before | 6.53, 6.54 | 6.54 | 7.00 |
| Optimized | 32.14, 31.95, 31.77 | 31.95 | 32.47 |

Median decode improved about 4.9 times. First-token time includes model
load. The three optimized trials loaded in 1.43–1.49 seconds and reached
the first token in 2.12–2.22 seconds. The two baseline trials took
4.77 seconds to first token. These file-cache-warm trials exclude the
initial download. Earlier runs with concurrent GPU workloads were slower.

Nsight Systems attributed 76% of the original kernel time to the
generic projection. The largest gain came from specialized packed
projections and exact integer code expansion using the FP32 significand.
Median routed Q4 kernel time fell from 319 to 80 microseconds across
the code expansion change. CUDA graphs replay static launch sequences.
A pinned ring allows up to eight prompt positions per wait. A trace of
ten input and eight output tokens used 17 graph launches and nine
stream waits. Each generated token still depends on the previous result.
The production GLM attention kernel splits longer cache scans into
16 spans, assigns adjacent warps to heads sharing keys, and keeps each
query in registers. A synthetic 8K scan took 344 microseconds median
before merging, compared with about 4,160 microseconds for the earlier
128-span implementation. These kernel times exclude the other layers
and do not describe end-to-end throughput. See the [parallelism audit](parallelism.md#flash-gguf).

## CPU performance: Sophon-4B on Ryzen 9 7950X3D

The same pinned Sophon-4B Q4_K_M file (`sophon:4b`, 2,497,280,704 bytes,
SHA-256 `c01eac9a05ec3ad98766110ef317da4d80a900305ec21098f13f6cbaffea7936`)
runs on CPU in both CFLLM and Ollama 0.40.26 (the Ollama model is created
from the identical file, so both report the same blob digest). Machine:
Ryzen 9 7950X3D (16 Zen 4 cores, AVX-512 with VNNI, F16C), no GPU.
Prompt: "Explain in simple terms why the sky is blue during the day and
red at sunset." Temperature 0, 128 generated tokens, 8,192 context,
one warmup and three alternating measured runs, medians reported.

| | CFLLM before | CFLLM after | Ollama |
|---|---:|---:|---:|
| Decode tok/s | 2.52 | 12.8 | 15.9–16.1 |
| Prefill tok/s | 2.92 | 53.5 | ~400 |
| Time to first token | 10.3 s | 0.62 s | ~0.13 s warm |
| Model load | 0.06 s | 0.06 s | 2.5–4.3 s cold |

The optimizations behind the "after" column, in order:

- CFabric emits hardware FMA (`vfmadd231`) for its vector and scalar
  multiply-add nodes when the host supports it (`X64F_FMA`, gated by
  `CF_X64_CPU`; CFLLM's Makefile now exports `CF_X64_CPU=native` on
  x86_64). Worth about +16% decode on its own. CFLLM `ba43406` side:
  this also made CFabric synthesize libgcc's `__cpu_model` and
  `__cpu_features2` at link time (CFabric `0f8dcb56e`), because
  host-compiled objects using `__builtin_cpu_supports` otherwise fail
  with `undefined symbol: __cpu_model`, and foreign `.init_array`
  entries are now harvested into the entry init list.
- Fused dequantize-and-dot kernels (`src/kernels/ggdot.c`,
  `src/kernels/ggavx.c`) replace `gg_unpack` into FP32 scratch plus a
  scalar dot in the Flash CPU projection path. AVX2/FMA forms are
  host-compiled and cpuid-dispatched; the 16-lane pool already
  existed. Decode 2.52 → 11.9 tok/s in that step.
- CPU prefill moved from single steps to batched chunks (now up to
  256 positions, `flash_prefill_chunk`), with the Q/K/V/O projections
  shared across tile positions and activations grouped through
  `gg_dot4`/`gg_dot8`. An AVX-512 dot8 kernel dequantizes each packed
  group once for eight activations (AVX2 registers spill beyond
  four). Prefill 2.92 → 53.5 tok/s across these steps.
- F16C vectorization of the attention cache: expansion on read,
  packing on write (bit-identical to the scalar `narrow()` conversion
  on tested values including subnormal/overflow edges), plus an AVX2
  FP32 dot and fused softmax rescale. A 613-token prompt improved
  from 20 to 50 tok/s prefill across these steps.
- Weight rows are prefetched 48 rows ahead in the projection loop,
  and RMS norm, rotary embedding and gated SiLU run over the lane
  pool instead of one thread.
- CFabric can emit 256-bit FP32 vectors (`VEC_F32x8`, CFabric
  `7389ba0d7`) for native x86-64 builds, but widening is opt-in
  (`CF_X64_VEC8=1`): measured on the 7950X3D it gave +2% prefill on
  Sophon-4B (whose hot paths are the host-compiled kernels above)
  but regressed Gemma4-31B CPU by ~18% wall time (55.6s → 67.9s for
  the same 20 tokens, identical output) from spill pressure in
  Chapel-heavy kernels. Default builds keep 128-bit vectors with
  FMA emission on; set `CF_X64_VEC8=1` at build time to experiment.

Measured and rejected (see [XP](rules/XP.md)): a per-row VNNI integer
dot path (won hot-cache microbenchmarks, lost 2.2× in situ when streaming
weights from DRAM; the batched form below succeeds), hoisting the FP16
cache expansion into an FP32 scratch slice (extra memory traffic regressed
long prompts), and pinning pool threads to physical cores (a taskset
signal that did not reproduce in-process; this machine swings ±10% between
sessions, so use alternating medians, not single runs).

The same fused kernels also fixed the Gemma4 CPU path, which still
unpacked weights scalar-wise per row: Gemma4-31B Q4_K_M on the same
machine (16 physical cores) went from 55.2s to 14.4s for a 30-token
prompt plus 20 generated tokens (identical output), i.e. prefill
~2.8 → ~8 tok/s and decode ~2.0 tok/s. Ollama on the identical file
measures decode 2.3 tok/s and prefill 36.9 tok/s there (14.7s warm
wall); CFLLM's wall time now includes its ~1s lazy-mmap load.

### Batched projection and grouped experts in CPU prefill

CPU prompt ingestion used to stream every weight matrix once per token.
Two changes make it stream once per chunk of up to 256 positions, on the
CPU path only.

**Grouped expert prefill.** A routed layer (Qwen3 MoE) reads each expert
once per chunk with all the prompt positions that selected it, instead
of once per position, so expert weight traffic is bounded by the layer's
expert count rather than by `positions x top_k`. The router runs once
for the whole chunk, the (position, expert) pairs are counting-sorted by
expert, and each expert's gate/up/down run as one projection over its
gathered positions. Routing weights and arithmetic match the
single-position path. Layers that also carry a shared dense branch keep
the existing single-position route. Qwen3-Coder-30B-A3B Q4_K_M on a
764-token prompt went from 22.4 to 39.8 tok/s prefill on its own. The
later per-lane expert version below keeps the same counting-sort order
but runs whole experts in parallel with private workspaces.

**Batched packed-weight projection.** For a tile of eight or more
activations, a packed Q4_K matrix is expanded once for the whole tile
and the reduction runs as a register-blocked FMA loop
(`gg_gemm` in `src/kernels/ggavx.c`, dispatched by
`gg_gemm_supported()`). The activation tile is transposed once, each
column block is packed into an L2-resident panel, and the accumulator
lives in registers across the whole reduction. The internal result is
kept as `[rows][tokens]` so every store is contiguous, and one transpose
produces the caller's `[tokens][rows]` layout. Rows are split over the
same lane pool the per-row kernels use.

Register tiles are compile-time constants of 12 rows by 32 tokens, with
8, 4, 2 and 1 row forms for the remainder, and the token tile is padded
to a multiple of 32. Both details are load-bearing: with a runtime tile
bound the accumulators spill to the stack, and sending remainder rows to
a scalar loop measured ~85x more expensive per element than the vector
path, which turned a 2.5x kernel win into an end-to-end regression.
See [XP](rules/XP.md).

Measured on this machine, 764-token prompt, alternating medians against
the same base without this change, greedy output byte-identical on the
counting, code and long-prompt oracles:

| Model | Before | After | Speedup |
|---|---:|---:|---:|
| Sophon-4B Q4_K_M | 48.1 | 59.3 | 1.23x |
| Qwen3-Coder-30B-A3B Q4_K_M | 22.2 | 43.7 | 1.97x |
| Gemma4-31B Q4_K_M | 8.5 | 11.3 | 1.32x |

The same ratios held when re-measured after this work was rebased onto a
master that had rewritten `fdecode.c` and `g4run.c` (1.23x, 1.97x and
1.32x again, from 48.05, 22.23 and 8.54 to 59.26, 43.70 and 11.30
tok/s). The gap that remains is arithmetic rather than structural: the
projection kernel reaches roughly a quarter of this core's FMA peak, and
attention still repeated the same KV-row reads per query head, which the
next section addresses.

`make build/ggemm-test && ./build/ggemm-test` compares the batched
projection against the per-row kernels on the shapes the decoders
request, including row counts that are not multiples of the register tile
and token counts that are not multiples of 32. It is part of
`make check`. `tools/bench-cpu-prefill.py` and `tools/check-greedy.py`
are the measurement and correctness gates used above; both compare two
binaries in one session so drift in page cache and clock affects both
sides equally.

Measured and rejected (see [XP](rules/XP.md)): spreading experts over
one shared projection workspace (slower than parallelising each
projection over rows; later per-lane workspaces made expert-parallel
win), and two cache-blocked GEMM formulations that accumulated into a
full-size buffer read and written per microkernel call.

### Shared KV rows and batched chunk attention

The Flash CPU attention loop walked query heads and unpacked the KV row
for each one. The cache stores KV rows, so with 32 query heads over 8 KV
heads (Sophon-4B) each row was read and unpacked four times per
position, and eight times with 4 KV heads (Qwen3-Coder-30B). Measured
attention was 28.6% of a 223-position chunk on Sophon, and the traffic
arithmetic matched the time: 223 positions x ~655 visible x 4 KB per
position x 4x x 36 layers = 86 GB at 20 GB/s = 4.3 s, measured 4.29 s.

`attend_group()` now works per KV-head group: it unpacks a KV row once
and scores every query head that shares it, keeping each head's online
softmax arithmetic and summation order unchanged. The chunk path no
longer calls `attend()` once per position (which was 95% of all prefill
dispatches on Sophon); one dispatch packs every chunk K/V row into the
FP16 cache and one more runs attention as (position, KV head) tasks
across the lane pool.

Q6_K was also added to the batched packed-weight projection
(`gg_dequant_q6k_block`): all 36 `ffn_down` matrices in Sophon Q4_K_M
are Q6_K and were still falling back to the per-row dot kernel.

Pool and phase accounting (`CF_POOL_STATS=1`, `CF_PHASE=1`) report
dispatch counts and the split between lock, lane-0 work and wait, so
synchronisation cost is measured rather than guessed at. An empty
16-lane dispatch costs 24 us in the condvar pool.

Measured on this machine, 768-token prompt, alternating medians,
greedy output byte-identical on the counting, code, short, long and
very-long oracles:

| Model | Prefill before | Prefill after | Decode before | Decode after |
|---|---:|---:|---:|---:|
| Sophon-4B Q4_K_M | 60.1 | 87.3 (1.45x) | 25.7 | 29.6 (1.15x) |
| Qwen3-Coder-30B-A3B Q4_K_M | 44.2 | 59.3 (1.34x) | 12.9 | 13.4 (1.04x) |
| Gemma4-31B Q4_K_M | 11.3 | 12.3 | - | - |

Attempts that lost (see [XP](rules/XP.md)): raising the lane cap from
16 to 32 (Sophon prefill +11% but Qwen3-Coder prefill -8% and decode
-10%/-16% on the two models from SMT contention and more expensive
wakeups).

### Projection setup cost and the lane-pool barrier

The batched projection kernel measured about 71 GMAC/s on one core in
isolation, but inside the decoder it was reaching only about 20 GMAC/s
per thread: the same kernel, wrapped in per-call setup. Each projection
call used to allocate and free its transposed activation and output
buffers (up to 10 MB for a gate/up matrix), zero the output buffer,
transpose input and output on the caller thread, and have each of the 16
lanes copy the activation panel into a private buffer even though the
transposed activation already has exactly the [column][token] layout the
microkernel reads. That came to several GB of memory traffic and page
faults per prompt.

The fix: one reusable workspace per decoder session (buffers grow to the
largest matrix and are reused, no per-call allocation); the microkernel
reads the transposed activation directly; the first column block stores
instead of accumulating, so the output buffer is never cleared; the two
transposes run as tiled lane-pool jobs, with loop order chosen so the
inner loop writes contiguous memory (scatter 0.16 s to 0.07 s per
chunk).

Work distribution in the projection changed from a static row split to
dynamic row-block claiming through an atomic counter. With 16 lanes on
a box that also runs other processes, a fixed split left most lanes
waiting for whichever lane was preempted or shared a core; pool wait was
1.5 s of 6.5 s prefill. Dynamic claiming cut it to 0.75 s.

The lane pool itself now spins briefly for the next generation before
blocking on its condition variable, and a dispatch publishes its task
without taking the mutex unless a worker is actually asleep (a sleepers
counter written with sequentially-consistent atomics, rechecked by the
worker after it announces itself, so a wakeup cannot be lost). An empty
dispatch cost 24 us with the plain condvar pool; pool wait is now 0.03 s
of a 5 s prefill and the remaining mutex time is about 1 ms.

Measured on this machine, 768-token prompt, alternating medians, greedy
output byte-identical on the counting, code, short, long and very-long
oracles:

| Model | Prefill before | Prefill after | Decode before | Decode after |
|---|---:|---:|---:|---:|
| Sophon-4B Q4_K_M | 88.5 | 159.5 (1.80x) | 13.0 | 15.3 (1.18x) |
| Qwen3-Coder-30B-A3B Q4_K_M | 58.7 | 105.0 (1.79x) | 15.0 | 17.5 (1.16x) |

The projection kernel is now close to the FP32 FMA ceiling of this core
(about 71 GMAC/s per thread measured in isolation). Further gains have
to come from outside the kernel: attention still runs as per-position
KV scans, and a packed integer dot with quantised activations is the
next candidate for the projection itself.

### Integer prefill, fused attention and chunk fixes

**Packed-weight integer GEMM.** Prefill projections now use a VNNI
`vpdpbusd` path when the host has AVX-512 VNNI and VL, the matrix is
Q4_K or Q6_K, and the column count is a multiple of 256. Activations are
quantised per 16-token tile and 256-column block into a 64-step layout:
each 64-byte vector is one 4-column slice for all 16 tokens, and a
32-bit weight word is broadcast across those 16 token lanes. Weights
stay packed; each lane claims four-row blocks, unpacks the row panel
once in L1 and reuses it over pairs of 16-token tiles. The FP32 path is
unchanged for other formats and non-VNNI hosts.

Q4_K keeps unsigned nibbles and signed activation bytes, matching
`vpdpbusd`'s unsigned×signed order, and accumulates its scale and min
terms in int32. Q6_K weights are signed (6-bit value minus 32), so the
activation bytes are biased by +128 and the operands are swapped; the
resulting `dp - 128 * sum_g(sc_g * sum_w_s_g)` bias term is one scalar
correction per row and block, eliminating the per-group `macc`
accumulator entirely. Persistent `GgScratch` buffers hold the quantised
activations, per-tile scales and group sums, so pack and scatter reuse
the same lane jobs as the FP32 path. The kernel reaches roughly
200 GMAC/s per core, about two thirds of this core's ~302 GMAC/s
single-core integer roof (FP32 FMA measures ~75 GMAC/s). Q4_K alone
measured ~180-200 GMAC/s and Q6_K ~205 GMAC/s in isolation.

The host-compiled object exposed two CFabric x86-64 linker bugs
(`cfabricorg/cfabric` `f289a155f`). First, merged `.rodata` was placed
only at 16-byte alignment, so a 64-byte-aligned AVX-512 constant pool
(the gather indices in the quantiser) ended up 32 bytes off modulo 64
and `vmovdqa32` segfaulted; the linker now propagates the maximum input
code and read-only section alignment into the output image. Second,
`R_X86_64_PLT32` relocations preceded by a tail `jmp` (opcode E9) to
`memset`/`expf` were treated as raw PC-relative references and rejected
silently with exit status 1; both `call` (E8) and `jmp` (E9) five-byte
rel32 forms are now relocated to the PLT stub. `tests/ggemm.c` also
covers the integer path on ragged row/token shapes; its relative
tolerance is 2e-3 for the quantised activations (the previous 1e-4 was
for the FP32 path), and a literal newline in an error string was fixed.

**Attention and chunk scheduling.** The Flash attention path now calls
one fused AVX2/F16C helper per KV row that unpacks the row once and
updates all query heads sharing it. It splits into three phases: all
vector dot products, all scalar `expf` calls, then call-free vector
updates, so libm calls do not force accumulator spills. Only one `expf`
is computed per score: if the score exceeds the running peak, the old
sum is rescaled and the new value is added with weight 1; otherwise the
existing sum stays and the new value is added with the exponential
weight. The common branch and peak branch each use one FMA; summation
order for the dot product is unchanged. Gemma4's FP32 cache got a
matching `gg_attend_f32` helper that handles the circular local-cache
wrap, keeps a 64-float (`eight ymm`) block of `y` in registers across
the whole KV scan, and reproduces the two-pass peak/softmax order.

On CPU the prefill chunk gate was still applying the CUDA attention
schedule boundary at 32 visible tokens. It rejected every chunk crossing
that boundary, so the first 32 prompt tokens went through the old
four-token path while later tokens used 256-token chunks. The schedule
check is now GPU-only; removing that stall took Qwen3-Coder's first chunk
from the 4-token path into the chunk engine and saved roughly a second
per prompt.

**Gemma4 CPU tile and routed experts.** Gemma4 CPU prefill keeps a
heap-allocated per-position workspace sized for 1024 positions instead
of fixed 32-row arrays that forced 24 complete weight passes for a
755-token prompt. The CPU workspace is about 340 MiB for the 31B model
(roughly 64 MiB each for `q` and `a`, 84 MiB each for `gate` and `up`,
plus hidden/local buffers); GPU/Metal keep the existing 32-row tile and
allocation sizes. A 755-token prompt now fits in one forward pass, and
CPU attention was optimized separately as above.

For Qwen3 MoE chunks, each lane now claims whole experts dynamically
with a private `GgScratch` and runs gather, gate/up, SiLU and down
serially, writing to disjoint sorted-token slices; a second parallel
pass accumulates the weighted expert outputs per token in original top-k
order, avoiding cross-lane races. The larger routed workspace holds
`nmax * top_k` token rows (about 44 MiB for Qwen3-Coder at `nmax=256`,
`d=2048`, `top_k=8`). `CF_POOL_STATS=1` shows Qwen3-Coder prefill
dispatches dropping from 96,530 to 3,745 jobs; prefill rose from about
140 to 218 tok/s. Routing small experts (fewer than 32 tokens) back to
the scalar per-row path with fewer dispatches was slower (about 115
tok/s), so experts keep the batched GEMM from eight tokens upward.

Measured on this machine, 7x paragraph prompt (755-768 tokens),
alternating medians against `build/cfllm-d4base` (pre-integer master),
greedy output byte-identical on the counting, code, short, long and
very-long oracles for all three models:

| Model | Baseline prefill | New prefill | Speedup |
|---|---:|---:|---:|
| Sophon-4B Q4_K_M | 162.5 tok/s | 332.4 tok/s | 2.05x |
| Qwen3-Coder-30B-A3B Q4_K_M | 103.0 tok/s | 218.1 tok/s | 2.12x |
| Gemma4-31B Q4_K_M | 16.0 tok/s | 41.5 tok/s | 2.60x |

A phase-timing run over an 839-token prompt split the 20.4 s Gemma4
forward pass into 2.9 s QKV, 2.7 s attention, 1.4 s output and 13.3 s
FFN, versus 4.2 s attention before the FP32 attention helper. The
remaining Gemma gap is mostly the 31B FFN projection arithmetic.

`tests/ggemm-test` covers the integer GEMM on ragged row/token shapes
and both K formats; `tools/check-greedy.py` gates byte-identical greedy
output for all three models, and `tools/bench-cpu-prefill.py` alternates
baseline and candidate within one session. Phase timers are available
with `CF_PHASE=1`, dispatch/pool counters with `CF_POOL_STATS=1`; the
short prompt benchmark is:

```sh
python3 tools/check-greedy.py --baseline build/cfllm-d4base --candidate build/cfllm-int
python3 tools/bench-cpu-prefill.py --baseline build/cfllm-d4base --candidate build/cfllm-int --repeat 3
```

See [XP](rules/XP.md) for the rejected variants and measurements.

Reproduce:

```sh
make -C ../cfabric && make -j16 cfllm
model=$(./cfllm pull sophon:4b)
./cfllm --cpu --no-think -n 128 run "$model" \
  'Explain in simple terms why the sky is blue during the day and red at sunset.'
printf 'FROM %s\nPARAMETER temperature 0\nPARAMETER num_ctx 8192\n' "$model" > /tmp/Modelfile.sophon
ollama create sophon4b-cmp -f /tmp/Modelfile.sophon
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"sophon4b-cmp","prompt":"Explain in simple terms why the sky is blue during the day and red at sunset.","stream":false,"options":{"temperature":0,"num_ctx":8192,"num_predict":128}}'
```

## Reproduce the checks

```sh
./tools/fetch-stories.sh
make fetch-gguf
make check check-gguf check-flash-cuda
FLASH_GGUF=$(./cfllm pull glm-4.7-flash) make check-flash-real
python3 tests/flash-http.py etc/sophon-flash.toml 2
FLASH_V_GGUF=glm-4.6v-flash FLASH_PROJECTOR=glm-4.6v-flash:mmproj sh tests/flash-vision.sh
./cfllm bench --cuda --no-think -c 8192 -n 40 --repeat 3 glm-4.7-flash
```

The model-free fixtures cover both GLM directories and malformed files.
The CUDA checks compare packed rows, repeated experts, attention, routing,
recurrent state and a vision matrix tile with known answers. Floating
point tests use an absolute tolerance of `5e-5 × (1 + |reference|)`.
On both full GLM Q4_K_M exports, CPU and CUDA produced `4` and the same
comma-separated sequence from one through five. Ollama produced the
same sequence on the local file. The GLM token test checks IDs against
the Hub reference tokenizer, including Unicode and a literal role marker.
The real-model parity check compares all 47 CPU and CUDA layer outputs
for the initial two positions and the selected experts at each routed
layer, plus each position's final logits. The tolerance is 0.001 for
relative L2 errors and absolute probability errors. Across both GLM
files the largest residual error was 2.28e-6 or less. Expert ordering
and greedy IDs matched exactly. For both GLM exports the test also feeds
16 prompt positions to the serial and four-position CUDA paths, adds
one continuation and compares the full cache and next-token logits
byte for byte. The verification test also checks all four vocabulary
rows against serial predictions, rejects a suffix and compares the
entire cache after the correction. These checks cover graph replay
and the transition to split attention.

For Qwen3.5, `make check-flash-cuda` includes a reduced-width synthetic
fixture with the fused 48-head projections. To check a full checkpoint
with separate projections, run
`./build/flash-parity-test "$(./cfllm pull copaw-flash:9b)"`.
Both tests compare all four commit lengths, recurrent state, live KV
and logits against serial CUDA, including the next prediction.

A separate llama.cpp CPU run used the same Hub GGUF and the 15-token
counting prompt. At each position, the three runs scored the same prefix
and the reference supplied the next input. The table covers the prompt
and all 13 generated tokens including the prediction of the final stop.
It compares the entire 154,880-element logit vectors before sampling.

| CFLLM backend | Matching top IDs | Median relative L2 | Maximum relative L2 |
|---|---:|---:|---:|
| CPU | 28/28 | 0.00900 | 0.16299 |
| CUDA | 28/28 | 0.00889 | 0.16328 |

Both CFLLM backends use FP32 dot products on unpacked weight values.
Numerical agreement with a different inference engine is weaker than
between the two CFLLM backends. Close rankings can change on other
prompts. The independent runner was compared at the output, with
intermediate activations compared only between CFLLM backends.
Alternative quantizations still need end-to-end testing.

On Linux, `--fill` pads the GLM prompt up to the context limit minus
the generation budget. Use a fresh scope per trial to record cgroup
peaks and swap alongside peak RSS.

```sh
for n in 1024 4096 8192; do
  systemd-run --user --scope -q -p MemoryMax=32000000000 -p MemorySwapMax=0 \
    python3 tools/bench-flash.py --contexts "$n" --fill
done
```

In the earlier Thor measurements, each CUDA run filled the indicated
context with its prompt and 40 generated tokens. All three runs had
zero swap and a peak RSS of 18.43 GB. First-token time includes model
load. The 1K and 8K trials overlapped other tests on the shared machine.

| Context | Prompt tokens | Load (s) | First token (s) | Prefill tokens/s | Decode tokens/s |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 984 | 1.46 | 46.13 | 22.03 | 26.11 |
| 4,096 | 4,056 | 1.45 | 142.59 | 28.74 | 23.65 |
| 8,192 | 8,152 | 1.52 | 383.75 | 21.33 | 18.19 |

RSS includes mapped weights. The cgroup peak can omit pages already
charged to another process and device allocations. On Linux, use
`--private-weights` with a local path to create a temporary in-memory
copy charged to the test scope. The host needs enough free RAM for the
copy. CFLLM itself still maps one file. Reported load time starts after
the copy is ready.

```sh
model=$(./cfllm pull glm-4.7-flash)
systemd-run --user --scope -q -p MemoryMax=32000000000 -p MemorySwapMax=0 \
  python3 tools/bench-flash.py "$model" --private-weights --contexts 8192 --tokens 8169
```

With a 23-token prompt and room for 8,169 output tokens, the private
copy test generated 148 tokens and stopped. The cgroup peak was
18,487,885,824 bytes, including 18,312,339,808 bytes of weights, with
zero swap. This test reserves an 8K cache. Use `--fill` above to actually
process a long prompt. Neither counter establishes whole-machine peak
memory. A constrained process group on Thor still needs confirmation
on a physical 32 GB machine.

## Directory comparison

A throwaway CFabric probe called `gguf_header`, `gguf_tensor` and
`gguf_bytes` on 17 Flash files and two controls. It read only the first
8–16 MiB of each remote GGUF and used the complete local Ollama and
TinyStories files. The computed padded tensor totals agreed with the 19
file lengths. This checks layout arithmetic only. Generation results are listed separately in the table above.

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

| Fixture | Layout class | Files | Smallest file | Coverage before this work |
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

To use the installed GGUF without a network request on this Thor,
read only the model layer from the local Ollama store.

```sh
store=${OLLAMA_MODELS:-/usr/share/ollama/.ollama/models}
manifest="$store/manifests/registry.ollama.ai/library/glm-4.7-flash/latest"
digest=$(jq -er '.layers[] | select(.mediaType == "application/vnd.ollama.image.model") | .digest' "$manifest")
model="$store/blobs/sha256-${digest#sha256:}"
./cfllm inspect "$model"
./cfllm --cpu -n 8 run "$model" 'What is 2+2? Answer with one digit.'
```

The expected result is a visible `4` followed by a clean stop.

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

### Measuring Metal synchronization

Run either short-reply check on a Mac with the shared Metal workspace.
Each 24-token request should use one prompt submission and one step
to detect the end of the reply. Each submission waits once. The check
reports dispatches and host synchronization counters for that last step.

```sh
python3 tools/bench-tev1.py --check-sync
python3 tools/bench-tev1.py --check-sync etc/ornith.toml
```

Run a single worker with `CFLLM_METAL_TRACE=1` to print one stderr
line per prompt batch, single step or speculative verification. For example,

```sh
CFLLM_METAL_TRACE=1 ./cfllm --metal -n 8 chat --json --timings etc/tev1.toml
```

Compare warm turns separately from the first weight load. `wall_ms` covers
the decoder call. `wait_ms` includes the GPU work that completes while the
CPU is blocked. Do not add it to `gpu_ms`. Metal command start and end
timestamps give `gpu_ms` and the gaps between consecutive commands in
that call (`gap_ms`). Check that `timestamps` equals `commands` before
using them. Other activity can run in these gaps. These timings do not
measure GPU core occupancy or memory bandwidth. The pool counters cover
only the submitting thread's lock acquisitions and condition waits.
View locks protect fallback GGUF mappings. Profiling adds overhead.
