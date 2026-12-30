# Getting started

[Build CFLLM](#build-cfllm), [generate a story](#generate-a-story), then
[chat in the terminal](#chat-in-the-terminal) or [start the HTTP server](#serve-the-same-model).
TinyStories 260K runs offline on CPU after a 1.2 MB download.

## Build CFLLM

Run the commands below from the CFLLM repository root. You need a C99
compiler and Make to build [CFabric](https://github.com/lasarux/cfabric).
Use CFabric `88f88be4d` or later for the native Chapel gfx1030 backend.
On Apple silicon, install the Xcode command line tools. The `pull` command uses `curl`.

If you don't already have CFabric next to this checkout, clone it first.

```sh
git clone https://github.com/lasarux/cfabric.git ../cfabric
```

Build both projects.

```sh
make -C ../cfabric
../cfabric/cfpkg build
```

CFLLM uses C for the service and storage, Chapel for model math and
CFabric to compile both. The package manifest [cfpkg.toml](../cfpkg.toml)
uses Make to order the build. With CFabric built, `make` also builds CFLLM.

On Apple silicon, `make` also builds the Metal libraries and generates
their shaders from Chapel. Install the Xcode command line tools for the
host compiler and linker. Use `make cfllm` for just the executable.

## Generate a story

```sh
make fetch-gguf
./cfllm -n 11 run etc/gguf.toml 'Once upon a time'
```

With the default greedy settings this prints
`Once upon a time, there was a little girl named Lily.` The `-n` limit
counts new tokens. Use `./cfllm list --paths` to find the cached GGUF. The
`make fetch-gguf` target installs `build/models/stories260K.gguf` for
`etc/gguf.toml`. For a single command without a profile, use
`./cfllm -n 11 run stories260K 'Once upon a time'`.

Use `./cfllm -h` for commands and `./cfllm help run` for prompt options.
Running `./cfllm` alone starts a [forwarding gateway](serving.md#forward-requests).

## JSON output

Place `-j` or `--json` before the command. For example, try
`./cfllm -j inspect build/models/stories260K.gguf` or
`./cfllm -j -n 16 run etc/gguf.toml 'Once upon a time'`.
GGUF inspection returns metadata fields for files, shortcuts and TOML
profiles. Text commands return an object
with the exit `status` and the complete `output` string, including newlines.
Chat emits one JSON object with `role` and `content` per completed reply.
Benchmarks already produce JSON Lines. Diagnostics stay on stderr.
A numeric `-j N` still sets server workers or benchmark clients.

Add `--timings` to JSON chat to measure a whole conversation in one process.

```sh
printf '%s\n' 'Once upon a time' 'Then Lily said' | ./cfllm chat --json --timings -n 16 etc/gguf.toml
```

Each `timings` object separates new prompt tokens (`prompt_n`) from reused
tokens (`cached_n`). `predicted_per_second` is the terminal decode rate
after the first token or verified prefix. `wall_ms` covers the turn,
including prompt processing. `proposed` and `accepted` count draft tokens
on this turn. `draft` identifies Qwen4 MTP or DFlash2, other proposals or
no proposals. The plain JSON chat format stays unchanged without this flag.

## Chat in the terminal

Run `./cfllm -n 32 chat etc/gguf.toml` and type `Once upon a time`.
Each line starts a turn. TinyStories continues the story. For conversation
with an instruction model, use a [chat profile](serving.md#local-profiles).
Use `/clear` to reset history, `/system TEXT` to change the system prompt
and start over, or `/bye` to exit. See `./cfllm help chat`.

The model stays loaded until you leave the session. You can pass the
first message after the model or pipe in lines. The Sophon 4B shortcut
downloads 2.50 GB on first use.

```sh
./cfllm --cuda -n 256 chat etc/gemma4.toml 'Suggest three names for a cat.'
./cfllm chat --system 'Answer in Spanish.' sophon:4b
printf 'My name is Alice.\nWhat is my name?\n' | ./cfllm -q chat sophon:4b
```

At `>>>`, try asking “Which name is the shortest?” after the cat question.
Each turn includes your earlier messages and the assistant's visible
replies. The terminal keeps history in memory. A separately enabled
[Gemma replay file](gemma-specialization.md) can still record token IDs.

To set a default for `chat` and plain `run` prompts, add this section to
a local profile such as [etc/sophon-flash.toml](../etc/sophon-flash.toml).

```toml
[chat]
system = "Answer in Spanish. Keep replies under three sentences."
```

`--system TEXT` overrides the profile for one launch. Use `--system ''` to
disable the default. During a conversation, `/clear` keeps the current
system prompt and `/system` alone removes it. HTTP requests and
`run --chat` or `--chat-stream` files provide their own messages.

`-n` limits each reply. The whole conversation, including template tokens,
must fit the context. If a turn is too long, shorten it, use `/clear` or
restart with a larger `-c` where supported. TinyStories continues plain
text across lines with a 512-token context. Its system prompt is a text
prefix. For Inkling use [the native profile](../etc/gpu/inkling-native.toml).

### Inspect special tokens

See [vocabulary groups and ID ranges](vocabulary.md) for the full tokenizer.

```sh
./cfllm inspect --special sophon:4b
./cfllm inspect --special etc/gemma4.toml
./cfllm inspect --special qwen3 /path/to/qwen3-8b
```

Each row gives the token ID, type and JSON-quoted spelling. GGUF and
tokenizer directories also show named roles such as `bos` (beginning of sequence) and `eos`
(end of sequence). The list includes user-defined tokens and unused
slots. Qwen tokenizer directories also list added tokens such as
`<think>` even when the tokenizer marks them as ordinary additions.

CFLLM selects a built-in chat template for the model. For example, on
Sophon the template inserts `<|im_start|>` and `<|im_end|>` around turns.
Typing those spellings in a message sends literal text. Use `--system`
to supply instructions in the template's system position.

## Serve the same model

```sh
./cfllm -p 9000 etc/gguf.toml
```

Leave the server running and send a request from a second terminal.

```sh
curl -sS http://127.0.0.1:9000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"stories260K","prompt":"Once upon a time","max_tokens":64,"temperature":0.8,"top_k":40,"top_p":0.95}'
```

Set `"stream":true` to receive server-sent events (SSE). TinyStories has
a 512-token context and accepts one user message for chat. See the
[API guide](api.md) for a streaming example.

Stop the server with Ctrl+C before changing profiles.

## Sampling

Edit the existing section of [etc/gguf.toml](../etc/gguf.toml) or
[etc/stories.toml](../etc/stories.toml) and restart the server. To use the same
defaults for a CLI prompt, run `./cfllm run etc/gguf.toml 'Once upon a time'`.

```toml
[sampling]
temperature = 0.8
top_k = 40
top_p = 0.95
# seed = 42
```

HTTP fields override the local profile for one request. Temperature ranges
from 0 to 2. Zero is the shipped greedy default and repeats the same answer.
Positive temperatures sample from the top K logits (0 keeps all 512), then
keep the smallest prefix reaching the selected probability mass
(`0 < top_p <= 1`). A fixed seed from 0 to 2147483647 makes sampling
repeatable. Without a seed each request starts with a fresh clock value.

## Choose a device for TinyStories

The following commands use the original checkpoint and its separate
tokenizer. After `make fetch-stories`, choose the command for your device.

```sh
make fetch-stories
./cfllm --cpu run etc/stories.toml hi
./cfllm --cuda run etc/stories.toml hi
./cfllm --hybrid -p 9000 etc/stories.toml
```

CPU is the default. The flags override `device = "cpu"`, `"cuda"`, `"hip"` or
`"hybrid"` in `[local]`. CUDA uses device 0 with one stream per worker.
The hybrid server assigns one worker to CUDA and the rest to CPU, so it
needs at least two workers. Each worker handles a whole request.

CFabric embeds PTX in the executable. The build needs no CUDA toolkit or
NVIDIA link libraries. Selecting CUDA loads `libcuda.so.1` with `dlopen`
and the driver compiles the PTX. An unavailable device fails explicitly.
For a short one-off prompt CPU can be faster, especially with a cold GPU.

The GPU holds the FP32 weights and KV cache. Greedy generation runs in chunks
of up to eight tokens while the CPU emits the previous chunk. Sampling uses
the same CPU sampler on both paths. GPU reductions and hardware exponential
and reciprocal square root instructions can change rounding near a tie.
Use `make bench-stories` and `make bench-stories-cuda` to compare setup,
the first request and repeated requests on your machine.

## Pull a GGUF or use a local file

List shortcuts and sizes with `./cfllm pull --list`. To get a local
path from Hugging Face, give `pull` the repository and the exact
file to choose a quantization. Append `@REV` to the repository to select
a commit or tag. The default revision is `main`. You can also paste a
repository URL followed by the filename, for example
`./cfllm pull https://huggingface.co/ggml-org/models tinyllamas/stories260K.gguf`.

```sh
model=$(./cfllm pull ggml-org/models tinyllamas/stories260K.gguf \
  --sha256 270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d)
./cfllm inspect "$model"
./cfllm -n 11 run "$model" 'Once upon a time'
```

`pull`, `inspect` and `run` also accept a direct HTTP(S) URL, a GitHub
release asset, or a GitHub or Hugging Face file page containing `/blob/`.
Quote URLs with query strings. To use a local file, pass its path to
`inspect` or `run`. CFLLM recognizes the GGUF header even without a suffix.

```sh
url='https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf'
./cfllm -n 11 run "$url" 'Once upon a time'
./cfllm inspect /path/to/weights.gguf
```

The first download uses `curl`. CFLLM checks the GGUF header and directory
before publishing a single file under `build/models/`. Use
`pull URL --sha256 HEX` to verify the contents and enable resume.
The cache key is the full download URL. Repeating the same URL
works offline and keeps the cached version even if a branch moves.
Choose a new revision to update. Only the download uses the network.
Generation requires a supported architecture and weight layout.

## Gemma 4 31B

The `gemma4:31b` shortcut selects the [Unsloth instruction model in Q4_K_M](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/blob/c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-Q4_K_M.gguf).
The first command downloads 18.32 GB and checks the pinned SHA-256.
Rerun the same command to resume an interrupted transfer.

```sh
./cfllm pull gemma4:31b
./cfllm inspect gemma4:31b
./cfllm --cuda -n 4 run gemma4:31b 'What is the capital of France? Reply with one word.'
```

You can skip `pull` and use the shortcut directly. If you already have
the file, use its path in place of `gemma4:31b` to avoid a second copy.
The text decoder also accepts the local model layer of Ollama's
Gemma 4 31B Q4_K_M with embedded vision weights.

CPU is the default and uses up to 16 threads. With `--cuda`, the NVIDIA
driver JIT-compiles the embedded PTX on device 0. The CPU prepares the
embeddings and rotary angles. Full CUDA runs all 60 decoder layers and
the vocabulary projection on the GPU. On SM 80 and newer, projections
for two or more rows use FP16 Tensor Core inputs and FP32 accumulation.
Single-row projections use FP32. Close token choices can change with
rounding. Use `--no-tensor-cores` for FP32 projections and single-token
decoding.

On Jetson AGX Thor the GPU reads the mapped Q4_K and Q6_K weights
directly. On GPUs without coherent host page tables the packed file must
fit in device memory for a one-time upload. If the file or KV allocation
is too large, [staged CUDA](gpu.md#memory-and-execution) uses GPU projections
and host attention. Radeon uses this split with `make hip` and `--hip`.

### Convert a GGUF for the packed CUDA path

`quantize` accepts a single GGUF path or model shortcut. It defaults to
`q4_k`. Use `q6_k` to retain more precision when converting a higher
precision source. Converting a low-bit source again can lose quality.
Increasing its bit depth cannot recover information already discarded.

```sh
./cfllm quantize gemma4:31b --dry-run
./cfllm quantize gemma4:31b build/models/gemma4-31b-q4_k.gguf q4_k
./cfllm --cuda -n 16 run build/models/gemma4-31b-q4_k.gguf 'What is 2+2?'
```

The converter refuses existing destinations and unsupported tensor
encodings. It converts matrix and expert tensors ending in `.weight`
whose row width is a multiple of 256. It preserves normalization and
router weights, vectors, incompatible widths and tensors already in the
target format. It keeps the tokenizer and rebuilds the aligned offsets.
The command supports the GGML formats cfllm can unpack. Model architecture
support and shape requirements for inference still apply.

For the pinned Gemma file, 55 tensors change from Q6_K to Q4_K.
That saves 1,036,062,720 bytes. Compare task accuracy and decode speed
before switching a server. To try the copy in the bundled server profile,
set `weights = "../build/models/gemma4-31b-q4_k.gguf"` under `[gemma4]`.

Run `./cfllm --learn etc/gemma4.toml` or set `learn = true`
under `[gemma4]` to reuse verified drafts in memory. Use `--no-learn`
to disable replay. A [file-backed replay](gemma-specialization.md#learn-draft-continuations-during-inference)
stores private prompt, reply and tool token IDs.

See [workload-specific inference](gemma-specialization.md) to record
channel activity, learn verified drafts in memory, fine-tune a smaller
GGUF from private replay and route requests between providers with the
`auto` model.

### Choose a context size

The default is 8,192 tokens. The model supports up to 262,144 tokens.
Use `-c` or change `context` under `[gemma4]` in the TOML profile.
Allow space for the system prompt, tool declarations, conversation and
output. `GET /v1/models` reports the active limit as `max_model_len`.

```sh
./cfllm --cuda -c 32768 etc/gemma4.toml
```

Fifty layers attend to a sliding window of 1,024 positions. Their rolling
buffers reserve 2,048 positions for tiled writes and prefix reuse. Ten global
layers attend to the entire sequence. The server allocates the FP32 key and
value cache at startup. Add the weights, workspace and driver memory to these
cache sizes.

| Context tokens | KV cache |
|---:|---:|
| 8,192 | 4.38 GiB |
| 32,768 | 8.13 GiB |
| 131,072 | 23.13 GiB |
| 262,144 | 43.13 GiB |

Plain CLI prompts use greedy decoding with thinking disabled and default
to 64 new tokens. Use `-n` to change the output limit.

### Serve Gemma on CUDA

Run `./cfllm etc/gemma4.toml` from the repository root. The
[server profile](../etc/gemma4.toml) uses one worker and keeps the model
loaded between requests. Set your OpenAI client's base URL to
`http://127.0.0.1:8181/v1` and the model to `gemma4:31b`. To change the
port for one launch, use `./cfllm -p 9000 etc/gemma4.toml`.

```sh
curl -sS http://127.0.0.1:8181/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma4:31b","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":16}'
```

Include the conversation history in each request. The server defaults
to greedy decoding and accepts `temperature` from 0 to 2, `top_p`, `top_k`
and `seed`. Set `stream` to `true` for [streaming replies](api.md#stream-a-reply).
The output limit defaults to 64 tokens. Use either `max_tokens` or
`max_completion_tokens` to change it.

### Speed up Gemma 4 decoding

Install [Google's Gemma 4 31B assistant](https://huggingface.co/google/gemma-4-31B-it-assistant)
once, then start or restart the server. The download is 939 MB. Allow
about 0.94 GB of extra device memory and temporary host space for loading.

```sh
./cfllm pull gemma4:31b-assistant
./cfllm etc/gemma4.toml
```

The profile sets `assistant = "auto"`. Look for `Gemma 4 MTP assistant ready`
on startup. The server can run without the assistant if the file is absent,
the GPU lacks Tensor Core support or the full model and assistant do not fit.
Use `--mtp` to require the assistant or `--no-mtp` to disable it. An explicit
`assistant = "path/to/model.safetensors"` resolves relative to the TOML file
and requires a compatible checkpoint. For a single CLI request, use
`./cfllm --cuda --mtp -n 64 run gemma4:31b 'Explain binary search.'`.

The assistant proposes a continuation and the 31B model checks several
positions in one pass. Each mismatch discards the rest of that draft.
The draft length adapts to recent matches. For greedy requests the server
can also borrow text from the current prompt or reply, even with `--no-mtp`.
Sampled requests draw from the target model only through the first mismatch.
Both paths support streaming and tool calls.

Run the [benchmark](testing.md#benchmark-generation) in a second terminal.

```sh
./cfllm bench -p 8181 --repeat 3 --cases tests/data/bench-gemma4.jsonl
```

The command measures one request at a time for three rounds. Decode speed
excludes the first token. Wall time includes prompt processing. Compare answer hashes
across builds. Verbatim copying usually accepts longer drafts than original
prose, so compare each workload separately.

On Jetson AGX Thor, the following median decode rates came from three
runs per build with one client, the same Q4_K_M target, a 4,096-token
context and temperature zero. The baseline was `73af033`. The updated
build used the assistant and the full 31B model. All four assistant
messages matched across builds, including the tool arguments.

| Request | Tokens after the first | Baseline tok/s | Updated tok/s | Updated total time |
|---|---:|---:|---:|---:|
| Python insertion sort | 47 | 6.29 | 25.57 | 2.13 s |
| Weather tool call | 11 | 6.22 | 11.87 | 1.80 s |
| Rain explanation | 31 | 6.32 | 11.24 | 3.05 s |
| Copy a supplied checklist | 157 | 5.98 | 67.92 | 5.86 s |

Only the copy workload exceeded 50 tok/s. Longer contexts, fewer accepted
drafts and other GPU activity can lower throughput.

### Compare Gemma with a local MLX server

Use `--openai-model` on **both** machines to measure end-to-end speed.
This mode divides the server's reported completion tokens by the full
HTTP request time, including prompt processing. It compares the answer
text or parsed weather call, ignoring generated tool call IDs. Use one
active workload per GPU and keep learning disabled for fresh-prompt
comparisons. The benchmark repeats the same requests.

On Apple silicon with [MLX-LM](https://github.com/ml-explore/mlx-lm)
installed, start a separate local server with the
[4-bit MLX checkpoint](https://huggingface.co/mlx-community/gemma-4-31b-it-4bit).
The CUDA profile uses a different weight format.

```sh
mlx_lm.server --model mlx-community/gemma-4-31b-it-4bit --port 8080 \
  --chat-template-args '{"enable_thinking":false}'
```

Run the first command in another terminal on the Mac and the second on
the machine running `./cfllm etc/gemma4.toml`. For another local server,
use its model ID and port. The endpoint must support tool calls and
report `usage.completion_tokens`.

```sh
./cfllm bench -p 8080 --repeat 3 --cases tests/data/bench-gemma4.jsonl mlx-community/gemma-4-31b-it-4bit
./cfllm bench -p 8181 --repeat 3 --cases tests/data/bench-gemma4.jsonl gemma4:31b
```

### Use PMAI with tools

Start the server, then run this command in a second terminal from the
repository root. Approve the read of `README.md` when PMAI prompts you.
The local server ignores the placeholder API key.

```sh
pmai --base-url http://127.0.0.1:8181/v1 --model gemma4:31b --api-key local \
  --tool-approval ask 'Use files_read to read README.md and reply with its first line.'
```

The first turn processes PMAI's system prompt and tool descriptions. On
later turns the server reuses identical prompt tiles that still have their
full attention window. The log reports new and cached prompt tokens and
times decoding separately. For [tool calls over HTTP or the CLI](api.md#gemma-4-tool-calls),
the caller runs the approved tool and sends its result back to Gemma.

## Model files

See the [CUDA and HIP profiles](gpu.md) for Qwen3, Qwen4, Gemma 4,
GPT-OSS, TinyStories and the native and Strata engines for Inkling.

| Input | Native support |
|---|---|
| GGUF | Inspect v2/v3 metadata. Run [Gemma 4 31B on CPU, CUDA or HIP](#gemma-4-31b), GPT-OSS 20B on [Metal](gpt-oss.md) or [CUDA and HIP](gpu.md), or the FP32 [stories260K fixture](https://huggingface.co/ggml-org/models/tree/main/tinyllamas). |
| Flash GGUF | Check the [supported architectures and layouts](flash.md#which-files-to-target) and [GPU profiles](gpu.md#choose-a-profile). Dense Qwen2 and Qwen3 use the [Flash server](flash.md#server-and-images). |
| Qwen3 NVFP4 | Run the [ModelOpt Qwen3-8B directory](tune.md#local-qwen3-8b-inference) with [qwen3.toml](../etc/gpu/qwen3.toml). |
| Inkling SQ15 | Use the [native profile](../etc/gpu/inkling-native.toml) with the SC117 pack and adjacent `strata-tokenizer/` directory. |
| SafeTensors | Inspect individual files. Run FP32 Stories with HF Llama names, split rotary pairs, tied output and adjacent `tok512.bin`. |
| Original TinyStories | `make fetch-stories` downloads the pinned checkpoint and tokenizer. Run `etc/stories.toml` or pass `build/models/stories260K.bin` directly with `tok512.bin` in the same directory. |
| Qwen4 NVFP4 | [Generate text](qwen4.md) through all 40 layers on CPU or NVIDIA Thor, or offload projections to CUDA or HIP. Verify greedy proposals from DFlash2 or the full target’s MTP layer. |

Pass the GGUF file to inspect metadata or [list special token IDs](#inspect-special-tokens).

```sh
./cfllm inspect build/models/stories260K.gguf
./cfllm inspect --special build/models/stories260K.gguf
```

Profile paths resolve relative to the TOML file. A leading `~/` uses
the current home directory.
