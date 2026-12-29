# CFLLM

**Local language models for your terminal and your apps.**

Chat in the terminal, run a single prompt or serve an OpenAI-compatible API
with streaming, tool calls, and structured JSON. Local profiles keep your
prompts on your machine.

CFLLM pairs a C server with [Chapel](https://chapel-lang.org/) kernels
compiled by [CFabric](https://github.com/lasarux/cfabric). Tested configurations
include [GPT-OSS 20B on Apple M1 Max](doc/gpt-oss.md) and
[Qwen4 on NVIDIA Jetson AGX Thor](doc/qwen4.md).

[CUDA and Radeon HIP profiles](doc/gpu.md) cover TinyStories, Qwen3,
Qwen4, Gemma 4, GPT-OSS and Inkling SQ15. Try
`./cfllm --cuda -n 8 run etc/gpu/qwen4.toml 'The capital of France is'`
or build with `make hip` and use `--hip` for AMD.
The profiles support [OpenAI tool calls](doc/gpu.md#tool-calls), including
[dense Qwen3 GGUF](etc/gpu/qwen3-gguf.toml) and
[native Inkling](etc/gpu/inkling-native.toml).
See [Radeon RX 6800 experiments](doc/radeon.md) for hardware checks.

Download SC117 Inkling 2 Mini SQ15 with `./cfllm pull inkling:sq15` (14.35 GB).
Run it with `./cfllm inkling --cuda MODEL PROMPT`
on NVIDIA or `./cfllm inkling --hip MODEL PROMPT` on Radeon RX 6800.
See [Inkling setup and verification](doc/radeon.md) for the tokenizer,
standalone chat server and CPU reference path.

For [coding tools and edits](doc/coding.md), start
`./cfllm etc/gpu/qwen3-code.toml` with Qwen3-8B NVFP4. The example
also trains a smaller model to choose a project test from Gemma labels.

To [distill a local chat teacher into a smaller model](doc/tune.md#distill-a-chat-teacher-into-a-smaller-model),
collect private training pairs with `cfllm distill`, then use `cfllm tune`.
For local Qwen3-8B NVFP4 and TinyStories experiments, see
[CPU inference, tool conversations and LoRA training](doc/tune.md).
Use [Qwen3 attention LoRA](doc/tune.md#tune-qwen3-query-and-value-projections)
to train query and value adapters through the frozen decoder.

## Try it on CPU

With [CFabric built in `../cfabric`](doc/getting-started.md#build-cfllm),
run the TinyStories demo from the repository root.

```sh
../cfabric/cfpkg build
make fetch-gguf
./cfllm -n 11 run etc/gguf.toml 'Once upon a time'
```

> Once upon a time, there was a little girl named Lily.

Use `./cfllm -h` for the command list and `./cfllm help run` for examples
of accepted arguments. See `./cfllm help options` for generation flags,
`./cfllm help env` for environment variables and `./cfllm help all` for both.
To [benchmark](doc/testing.md#benchmark-generation) the demo, run
`./cfllm bench -n 11 --repeat 3 etc/gguf.toml 'Once upon a time'`.

## Run a GGUF

Pass a local file, a direct URL or a GitHub file link to `inspect`, `chat`
or `run`. To [choose a file on Hugging Face](doc/getting-started.md#pull-a-gguf-or-use-a-local-file),
use `./cfllm pull OWNER/REPO FILE.gguf`. It prints the cached path.
Run `./cfllm pull --list` to see shortcuts, download sizes and local
cache paths without contacting the Hub.

See [recommended models](doc/models.md) for memory estimates, coding
models and tested binary and ternary GGUFs. Try a small download with
`./cfllm --cuda -n 64 run bitnet:2b "Why is the sky blue?"`.

The [Gemma 4 31B shortcut](doc/getting-started.md#gemma-4-31b)
downloads an 18.32 GB Q4_K_M file once. Use `--cuda` for NVIDIA, `--hip`
for AMD or omit the flag to run on CPU.

```sh
./cfllm --cuda -n 4 run gemma4:31b 'What is the capital of France? Reply with one word.'
```

[GLM-4.7-Flash and other Flash GGUFs](doc/flash.md) support text generation
on CPU, CUDA and Radeon HIP.
The default memory estimate limit is 32 GB. The GLM shortcut downloads
18.31 GB on first use. Try `sophon:4b` for a 2.50 GB download.

```sh
./cfllm --cuda -n 64 run glm-4.7-flash 'Explain why the sky is blue.'
```

For a [multi-turn conversation](doc/getting-started.md#chat-in-the-terminal),
use `chat`. Type `/clear` to start over or `/bye` to exit. You can set a
default system prompt in the TOML profile and inspect the tokenizer's markers.

```sh
./cfllm chat --system 'Keep replies short.' sophon:4b
./cfllm inspect --special sophon:4b
```

See the [supported layouts](doc/getting-started.md#model-files) before
downloading other large files. GGUF metadata alone cannot tell CFLLM how
to execute an unfamiliar model.

[Start a local server](doc/getting-started.md#serve-the-same-model) ·
[API guide](doc/api.md) · [All documentation](doc/README.md)
