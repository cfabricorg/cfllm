# Text diffusion

Start with the BF16 block model for chat or the small character model for
a CPU demonstration. Build with `make -j5 cfllm` from the repository root.
The native paths use the existing CFabric build, CPU pool and CUDA driver.
The CUDA driver JIT compiles the embedded PTX.
The packed Q/K/V reduction uses multiple outputs from one Chapel `forall`
loop, introduced in CFabric `cf920eeff`. CFabric `85146a163` adds packed
half arithmetic for Q4_0 weights. Older builds expand these weights to
FP16 at load time. CFabric `57a7a2d84` also supports multidimensional
projection grids, avoiding integer division in the CUDA kernels.
CFabric `0d5acf2dd` stores adjacent FP32 projection outputs in pairs.
Earlier versions use two scalar stores.

```sh
./cfllm pull qwen3-bd3lm:0.6b
./cfllm chat qwen3-bd3lm:0.6b
./cfllm run qwen3-bd3lm:0.6b --auto -n 64 --steps 32 'Explain recursion.'
./cfllm pull mdlm:11m
./cfllm run mdlm:11m 'KING:' -n 64 --temperature 0.8 --seed 42
./cfllm help diffusion
```

Terminal chat loads the model once and includes previous turns in the
prompt. Use `/clear` to reset history, `/system TEXT` to change the system
prompt, or `/bye` to quit. For a local A2D snapshot use
`./cfllm diffusion chat DIR --mode block` or `--mode mdlm`.

Terminal BD3LM chat reuses complete blocks when their token IDs match
the start of the next turn. It recomputes the partial block and reports
new and cached prompt tokens separately. `/clear` and `/system` reset reuse.
Set `CFLLM_NO_DIFF_CACHE=1` for a cold comparison. HTTP requests and
`run --repeat` always evaluate the entire prompt.

## Model selection

| Shortcut | Download | Attention | Prompt plus output limit |
|---|---:|---|---:|
| [mdlm:11m](https://huggingface.co/ashishk1331/MDLM-TinyShakespeare) | 46 MB | Full, 65 characters, CPU | 256 |
| [qwen3-mdlm:0.6b](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1) | 1.50 GB | Full, BF16 | 256 |
| [qwen3-bd3lm:0.6b](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1) | 1.50 GB | Block, BF16 | 2048 |
| [qwen3-diffusion:0.6b](https://huggingface.co/RemydreScarlet/qwen3-0.6b-diffusion-bd3lm-GGUF) | 342 MB | Block, Q4_0 GGUF | 2048 |

`pull` pins revisions and checks SHA-256 on download. The BF16 shortcuts
also download the tokenizer and configuration. The two A2D snapshots have
identical configuration files. For an existing directory, choose the
matching `--mode mdlm` or `--mode block` explicitly. Supply `config.json`,
`model.safetensors`, `vocab.json`, `merges.txt` and `tokenizer_config.json`.
Native inference never imports model repository code. The loader accepts
the supported Qwen3 0.6B layouts only. Review each model card and license
before distributing weights or derived models.

The [masked diffusion](https://arxiv.org/abs/2406.07524) sampler starts
with a fixed number of holes. At each pass the model predicts the original
token **at each masked position**. The most confident candidates become
permanent. Full attention reads both sides of each hole. It recomputes
the entire sequence as the known positions change.

[Block diffusion](https://arxiv.org/abs/2503.09573) caches earlier blocks
and allows all positions in the active block to see one another. The
prompt can end partway through a block. Its tokens stay fixed, and each
completed block is encoded with its final IDs before reuse. Only a
contiguous finalized prefix is emitted. A stop token ends a completion
when that prefix reaches it.

- `-n` sets the output canvas length, default 32. Changing it can change
  the answer, including the first token. `--raw` skips the Qwen chat template.
- `--steps` sets a target denoising budget, default 16. Divide it by the
  number of output blocks, rounding up. A partial initial block can add
  passes. No block takes more denoising passes than its length. The
  reported count excludes prompt encoding and committed block refreshes.
- `--block-size` accepts 1 through 256. Defaults are 32 for block models,
  64 for Qwen MDLM and 256 for character models. On full models this
  groups the positions to fill while retaining full attention.
- `--threshold 0.95` additionally accepts predictions at or above 95%
  confidence. The scheduled minimum still guarantees progress.
- Greedy decoding is the default. `--temperature` accepts 0 through 2.
  Nonzero temperature uses a seeded categorical draw and host-side scores.
  `--seed` defaults to 42. Near ties can differ across devices.
- `--threads` controls 1 to 16 CPU lanes. Terminal chat defaults to
  `--auto`. Other native diffusion commands default to CPU.
  `--auto` chooses packed CUDA on detected NVIDIA compute capability 8+
  and CPU otherwise. `--cuda` prepares Tensor Core tiles once, reuses
  packed activations across projections and reduces greedy scores on
  device. `--cuda-compact` reads weights directly to save Q4 memory.
  Both CUDA paths use FP32 accumulators with split high and residual
  activation fragments. Explicit device selection wins over `--auto`.
  Packed diffusion replays repeated layer launches with CUDA Graphs
  when the driver supports them. Set `CFLLM_NO_DIFF_GRAPH=1` to compare
  with direct launches.

## Qwen4 and hybrid checkpoints

For fast verified generation use [DFlash2 on CUDA](qwen4.md#limit-dflash2-proposals).
The full profile enables it by default. The alternative
[OVERTONE](https://huggingface.co/metask-ai/MetaDlm-35B-A3B) download
adds about 341 MiB of draft weights to the existing full
[Qwen4 installation](qwen4.md#check-the-model-files). It relies on the
target's vocabulary, routed experts and committed attention state. Use
coherent CUDA and the full RadixArk target. Exuo has different token IDs.

```sh
./cfllm chat qwen4 --dflash
./cfllm pull overtone
./cfllm chat qwen4 --diffusion overtone
./cfllm --diffusion overtone --block-size 8 -n 48 run qwen4 'def fibonacci(n):'
python3 tools/bench-overtone.py --tensor-cores -n 48 'def fibonacci(n):'
```

OVERTONE previews a known anchor and three or seven masked tokens. It
runs all 40 layers and uses a GRU to choose among candidates. The profile
limits the draft vocabulary. The target verifies each proposed prefix and
supplies corrections or a bonus token. Use greedy decoding. Sampling with
multiple candidates bypasses the neural draft. Use either a downloaded
adapter directory or the shortcut after `--diffusion`. Run with a warm
server to amortize loading and the per-layer weight merges.

[Clover](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) is
a separate BF16 model. Allow about 69.34 GB on disk plus runtime memory.
The optional Python backends need PyTorch, safetensors and Transformers
on the `python3` path. Use Python 3.11+ for the Qwen4 trainer. The CUDA
MoE path uses grouped matrix multiplication when PyTorch provides it. The loaders
read local data files without importing code from checkpoints.

```sh
./cfllm pull clover:35b
./cfllm chat clover:35b --cuda --strategy block
./cfllm diffusion clover build/models/clover 'Explain recursion.' --strategy spec -n 32
```

`block` commits high-confidence positions iteratively, `ar` is causal
greedy decoding, and `spec` checks a block against causal predictions.
Use `--steps` to limit iterations per block, or `--threshold` to control
how many positions become fixed per pass. The small CPU and CUDA tests
in `tests/block-diffusion.py` cover generated fixtures. Validate the full
Clover checkpoint on the intended device before relying on it.

### Fit a draft adapter

Use a fresh output path and one JSON object per line. Supply `text`,
a `prompt` and `completion` pair, or `messages` ending with an assistant
message when the tokenizer has a chat template.

```json
{"prompt":"The capital of France is","completion":" Paris. The Seine runs through the city."}
```

```sh
./cfllm pull qwen3.5-base:0.8b
./cfllm train diffusion-adapter qwen3.5-base:0.8b data.jsonl build/q35.safetensors --cuda --steps 100
./cfllm diffusion hybrid qwen3.5-base:0.8b 'The capital of France is' --raw --adapter build/q35.safetensors --strategy spec

./cfllm train diffusion-adapter qwen4 data.jsonl build/q4.safetensors --cuda --steps 100
./cfllm --diffusion overtone --adapter build/q4.safetensors -n 48 run qwen4 'The capital of France is'
```

The [Qwen3.5 Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)
trainer fits preview-only low-rank projections, a mask offset and
bidirectional DeltaNet parameters. It alternates fully and partially
masked targets. The Qwen4 trainer requires the downloaded OVERTONE
weights. It streams frozen previews from the native CUDA decoder and
trains a bidirectional residual before output projection on masked rows.
It keeps the backbone, OVERTONE weights and GRU frozen. Match the training
`--block-size` (4 or 8, default 8) and `--tensor-cores` at inference.
Compare held-out draft acceptance and end-to-end speed against the
untuned adapter. Low training loss alone does not establish a speedup.

## Infilling

```sh
./cfllm infill qwen3-mdlm:0.6b --auto -n 6 --steps 6 'int add(int a, int b) {<mask>}'
./cfllm infill mdlm:11m -n 8 'KING:<mask>my lord.'
```

Supply one literal `<mask>`. The result contains only the insertion.
The suffix occupies fixed positions after the hole. With a nonempty
suffix, stop tokens are excluded. Block attention cannot condition on
future blocks, so infilling requires a full-context model. A chat-trained
checkpoint can perform poorly on raw code insertion.

## Train from scratch

```sh
./cfllm diffusion train train.txt build/tiny.safetensors --dim 64 --layers 2 \
  -n 64 --batch 4 --steps 500 --eval dev.txt
./cfllm diffusion run build/tiny.safetensors 'Once' -n 48 --temperature 0.8
```

Training text can contain printable ASCII, tabs, LF and CR. Supply at
least one training window per file. Keep development text separate.
The trainer selects contiguous windows of length `-n` (1 to 256). Width
can be 32 or a multiple of 64 up to 384, with 1 to 12 layers. The output
is a new FP32 SafeTensors file for native CPU inference. Existing files
are preserved. Optimizer state is omitted.

The character transformer uses a time embedding, unrestricted attention,
rotary positions, RMSNorm and SwiGLU. Each example draws a mask probability
`t` from 0.001 to 1. A masked token contributes cross-entropy divided by
`t × window length`. An uncorrupted example contributes zero. AdamW
updates all parameters after averaging the batch and clipping the gradient
norm to 1. Evaluation reuses 32 fixed corruptions within each run.

For 10,988,160 parameters use [the training profile](../etc/diffusion-10m.toml).
Paths in the profile are relative to its directory. Later CLI flags
override numeric settings. The optional CUDA trainer needs a `python3`
on PATH with CUDA PyTorch, BF16 support and `safetensors`.

```sh
./cfllm train diffusion etc/diffusion-10m.toml train.txt --eval dev.txt --cuda
./cfllm diffusion run build/diffusion-10m.safetensors 'KING:' -n 96 --steps 64 --temperature 0.9
```

CUDA uses batched scaled dot product attention, FP32 master parameters,
BF16 autocast, fused AdamW and CUDA graph replay after three updates.
CPU and CUDA use different random streams. They share the checkpoint
layout and objective. On Jetson AGX Thor, a 5,000-step CUDA run over
[Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)
used the first 1,000,000 bytes for training and the remaining 115,394
for evaluation. With 32 windows of 128 characters per step, it averaged
211,175 input characters/s. Held-out denoising loss fell from 4.463 to
1.675. Samples still contain repetitions and spelling errors.

## Fit a reply adapter

```sh
./cfllm diffusion eval qwen3-bd3lm:0.6b dev.jsonl --cuda
./cfllm tune diffusion qwen3-bd3lm:0.6b train.jsonl build/code.adapter --epochs 3 --cuda
./cfllm diffusion eval qwen3-bd3lm:0.6b dev.jsonl --adapter build/code.adapter --cuda
./cfllm run qwen3-bd3lm:0.6b --adapter build/code.adapter --cuda 'Explain recursion.'
```

Use one chat object per line. A minimal example is

```json
{"messages":[{"role":"user","content":"Two plus two?"},{"role":"assistant","content":"Four."}]}
```

The rank-8 LoRA update trains the output head only. The base stays
frozen. CUDA accelerates the forward pass and the CPU updates the
adapter. Each assistant reply is supervised separately, with random
reply masking during fitting and all reply positions masked during
evaluation. Qwen includes the end-of-turn label. Compare loss and exact
masked-token hits on held-out examples. The adapter is bound to the base
weights. Character models support a single user and assistant pair.

## Local HTTP server

```sh
./cfllm diffusion serve qwen3-bd3lm:0.6b --cuda -p 8181 -n 64 --steps 32
```

The server listens on loopback with one worker. Check `GET /health` and
`GET /v1/models`. Use the model ID `diffusion` for text or chat requests.

```sh
curl -N http://127.0.0.1:8181/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"diffusion","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":16,"steps":8,"stream":true}'
```

For `POST /v1/completions` supply `prompt` and, on full models, an optional
`suffix`. Supported controls include `max_tokens` or `max_completion_tokens`,
`temperature`, `seed`, `steps`, `threshold`, and `stream_options.include_usage`.
This endpoint serves one completion per request. Tools, structured JSON,
custom stops and top-p/top-k filtering are unsupported.

## Measure speed and quality

```sh
./cfllm run qwen3-bd3lm:0.6b --cuda --repeat 5 -n 64 --steps 16 'Explain recursion.'
python3 tools/bench-diffusion.py --causal /path/to/Qwen3-0.6B --steps 16
```

The optional causal directory is an unmodified
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
snapshot. `diffusion run DIR --mode ar` uses causal prefill and next-token
decoding with the same projection kernels, tokenizer and chat template.
The benchmark downloads missing diffusion shortcuts. It emits JSONL
with the first answer and timed samples after one warmup. Add
`--power /path/to/power1_input` to sample a hardware monitor in microwatts.
Power estimates include all activity on that rail and have no idle subtraction.

Jetson AGX Thor, CFLLM `7b5972d`, CFabric `0d5acf2dd`, packed CUDA,
batch one, prompt of 27 tokens, limit of 64,
block size 32, greedy, 16 requested steps. The prompt was “Write a C
function that returns the larger of two integers. Code only.” Times are
medians of four warm requests, including prefill and excluding model load.
Throughput uses total committed tokens divided by total wall time. Energy
is an estimate from the board VIN sensor at 20 ms intervals.

| Model | Generated | Passes | First token | Elapsed | Tokens/s | J/token | Device buffers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Causal BF16 | 58 | 59 | 8.1 ms | 502 ms | 114.6 | 0.47 | 1.995 GB |
| MDLM BF16 | 53 | 16 | 14.5 ms | 235 ms | 225.9 | 0.38 | 1.729 GB |
| BD3LM BF16 | 64 | 21 | 7.8 ms | 183 ms | 349.0 | 0.21 | 1.995 GB |
| BD3LM Q4_0 | 64 | 21 | 3.8 ms | 98 ms | 640.2 | 0.12 | 0.915 GB |

Device buffers count the model, tiles, KV cache and working arrays,
excluding CUDA runtime overhead. A separate Q4 compact run used 0.83 GB
and took 498 ms. The BF16 block answer contained a valid function followed
by an unfinished example. MDLM and Q4 emitted invalid C. At 32 requested
steps the BF16 block model returned a complete 37-token function in about
206 ms, passing `cc -std=c11 -Wall -Werror -fsyntax-only`. These numbers
cover one prompt. The [paired CUDA runs](rules/XP.md#share-q4-scales-and-combine-the-first-block-pass)
compare 22 warm requests per build at each model's default block size.
Inspect the answers and test several budgets on your data.

## Experimental local engines

These optional Python runners require PyTorch, safetensors and Transformers
with DiffusionGemma and Ministral3 support. Tested with Transformers
5.14.1 and PyTorch 2.13. Put that environment's `python3` on PATH. Supply
local snapshots with tokenizer files. CUDA is the default here. Use
`--cpu` for host execution. Neither runner loads custom repository code.

```sh
./cfllm diffusion nemotron /path/to/nemotron 'What is 2 + 2?' -n 24 --strategy spec
./cfllm diffusion gemma /path/to/gemma 'Once upon a time' -n 24 --steps 16
```

- [Nemotron Labs Diffusion 3B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B/tree/0d51902da1f8869f83413ce642fab402fa5641e0)
  uses fused QKV and gate/up weights, a fixed KV cache and CUDA graph
  replay. `--strategy spec` drafts a block, causally verifies it and
  commits the matching prefix. `--strategy ar` is the greedy control.
  `--strategy block` skips verification and can repeat words.
  The speculative and AR runs matched on the 24-token arithmetic check
  in 15 and 25 forward passes respectively. `--no-graph` disables replay.
- DiffusionGemma uses the Transformers entropy-bound sampler. Tested
  on CPU and CUDA with the [tiny MoE checkpoint's hf directory](https://huggingface.co/shibatch/tinydiffusiongemmamoe4m/tree/d6573461d1017af37e442834c3885646fc7b292a/hf).
  Full-size Gemma weights are unverified.

These engines support local single-prompt generation only.

## Checks

```sh
make check
make check-diffusion-kernels
make check-diffusion-cuda
python3 -B tests/diffusion-reference.py --cuda
python3 tests/diffusion-cuda.py --causal /path/to/Qwen3-0.6B
python3 tests/diffusion-backends.py --gemma /path/to/gemma --nemotron /path/to/nemotron
```

The default suite needs no model download for diffusion.
`check-diffusion-kernels` checks the CUDA projections, Chapel reductions
and attention against scalar references without a checkpoint.
`check-diffusion-cuda` includes those checks and fetches the three Qwen
diffusion snapshots if missing. The reference
test compares native losses and all updated tensors against autograd and
can run without `--cuda` for just the CPU checks.
