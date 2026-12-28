# Getting started

Use TinyStories 260K to try the CLI and the local API on CPU. The model
download is about 1.2 MB. Once you have the weights you can run it offline.

## Build CFLLM

Run the commands below from the CFLLM repository root. You need a C99
compiler and Make to build [CFabric](https://github.com/lasarux/cfabric).
Use CFabric `88f88be4d` or later for the native Chapel gfx1030 backend. On Apple silicon,
install the Xcode command line tools. The TinyStories download uses
`curl` and `sha256sum`.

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

On Apple silicon, build `cfabric` and `libcfabric.dylib` from the same
checkout. The build uses the library's Chapel frontend to generate C
for CFabric's source-only Mach-O linker. Run `make metal` separately to
build the optional Apple Metal libraries using Xcode.

## Generate a story

```sh
make fetch-gguf
./cfllm run build/models/stories260K.gguf 'Once upon a time'
```

You can also pass a profile to `run`. Use `-n` to limit the number of new
tokens. For example, this command generates the first sentence.

```sh
./cfllm -n 11 run etc/gguf.toml 'Once upon a time'
```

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

The [GGUF profile](../etc/gguf.toml) runs locally. Running `./cfllm` with
no profile starts the [forwarding gateway](serving.md#forward-requests)
instead. Stop the server with Ctrl+C before changing profiles.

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

`pull` prints a local path. Give it a Hugging Face repository and the exact
file to choose a quantization. Append `@REV` to the repository to select
a commit or tag. The default revision is `main`.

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
prompt, embeddings and rotary angles. CUDA runs all 60 layers and the
vocabulary projection. Parallel FP32 reductions can change close token
choices. A CUDA error stops generation.

On Jetson AGX Thor the GPU reads the mapped Q4_K and Q6_K weights
directly. On GPUs without coherent host page tables the packed file must
fit in device memory for a one-time upload. Also allow up to 1.72 GiB for
the KV cache plus workspace and driver memory. If either allocation is too
large, [staged CUDA](gpu.md#memory-and-execution) uses GPU projections
and host attention. Radeon uses this split with `make hip` and `--hip`.

Generation is greedy with thinking disabled. The prompt,
chat markers and previous output tokens must fit in 1,024 positions.
The CLI accepts up to 8,192 bytes of user text. `-n` defaults to 64 new tokens.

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

Include the conversation history in each request. Omit `temperature` or
set it to zero. Set `stream` to `true` for [streaming replies](api.md#stream-a-reply).
The output limit defaults to 64 tokens. Use either `max_tokens` or
`max_completion_tokens` to change it.

## Model files

See the [CUDA and HIP profiles](gpu.md) for Qwen3, Qwen4, Gemma 4,
GPT-OSS, TinyStories and the local Strata launcher for Inkling.

| Input | Native support |
|---|---|
| GGUF | Inspect v2/v3 metadata. Run [Gemma 4 31B on CPU, CUDA or HIP](#gemma-4-31b), GPT-OSS 20B on [Metal](gpt-oss.md) or [CUDA and HIP](gpu.md), or the FP32 [stories260K fixture](https://huggingface.co/ggml-org/models/tree/main/tinyllamas). |
| SafeTensors | Inspect individual files. Run FP32 Stories with HF Llama names, split rotary pairs, tied output and adjacent `tok512.bin`. |
| Original TinyStories | `make fetch-stories` downloads the pinned checkpoint and tokenizer. Run `etc/stories.toml` or pass `build/models/stories260K.bin` directly with `tok512.bin` in the same directory. |
| Qwen4 NVFP4 | [Generate text](qwen4.md) through all 40 layers on CPU or NVIDIA Thor, or offload projections to CUDA or HIP. Verify greedy proposals from DFlash2 or the full target’s MTP layer. |

Use `./cfllm inspect build/models/stories260K.gguf` to read the model
metadata. Paths inside profiles resolve relative to the TOML file.
A leading `~/` uses the current home directory.
