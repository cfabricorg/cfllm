# CFLLM

**Run local language models in the terminal or behind an OpenAI-compatible API.**

Chat, stream text, call tools and request structured JSON. Train a smaller
model on reviewed answers or let a worker learn reusable drafts while it
serves requests. CFLLM pairs a C server with [Chapel](https://chapel-lang.org/)
kernels compiled by [CFabric](https://github.com/lasarux/cfabric).

## Build and try it on CPU

From the repository root, with [CFabric built next door](doc/getting-started.md#build-cfllm),
build CFLLM and download the 1.2 MB TinyStories demo.

```sh
../cfabric/cfpkg build
make fetch-gguf
./cfllm -n 11 run etc/gguf.toml 'Once upon a time'
```

> Once upon a time, there was a little girl named Lily.

## Pull and inspect a model

```sh
./cfllm pull --list
./cfllm pull sophon:4b
./cfllm inspect sophon:4b
./cfllm inspect --special sophon:4b
```

`pull --list` shows shortcut names, download sizes and cached paths
offline. `pull` prints the local file name. `inspect` shows the model
layout and memory estimate. Add `--special` to see tokenizer control IDs.

| Shortcut | Download | Try it for |
|---|---:|---|
| `falcon-e:1b` | 0.67 GB | Small ternary model on CPU or CUDA |
| `bonsai:8b` | 1.16 GB | Binary weights and code edits |
| `sophon:4b` | 2.50 GB | Terminal chat and the examples below |
| `glm-4.7-flash` | 18.31 GB | Coding with routed experts |
| `gemma4:31b` | 18.32 GB | Tool calls and teacher answers |

Use `./cfllm pull OWNER/REPO FILE.gguf` to [select a Hugging Face file](doc/getting-started.md#pull-a-gguf-or-use-a-local-file).
You can also pass a local GGUF, direct URL or GitHub file link to `inspect`,
`chat` and `run`. Check [supported layouts](doc/getting-started.md#model-files)
and [memory requirements](doc/models.md) before downloading large weights.

## Chat or run a single prompt

```sh
./cfllm --cpu -n 32 run sophon:4b 'What does git status show?'
./cfllm --cpu -n 32 chat --system 'Keep replies short.' sophon:4b
```

In [interactive chat](doc/getting-started.md#chat-in-the-terminal), type
`/clear` to start over or `/bye` to exit. You can also save a default
system prompt under `[chat]` in a TOML profile.

On NVIDIA, use `--cuda`. On AMD, build with `make hip` and use `--hip`
with a [supported GPU profile](doc/gpu.md).

```sh
./cfllm --cuda -n 64 run glm-4.7-flash 'Write a C function to reverse a list.'
./cfllm --cuda -n 64 run gemma4:31b 'Explain why integer division can round down.'
```

## Training and distillation

To [distill a local chat teacher into a smaller model](doc/tune.md#distill-a-chat-teacher-into-a-smaller-model),
collect private training pairs with `cfllm distill`, then use `cfllm tune`.
For local Qwen3-8B NVFP4 and TinyStories experiments, see
[CPU inference, tool conversations and LoRA training](doc/tune.md).
Use [Qwen3 attention LoRA](doc/tune.md#tune-qwen3-query-and-value-projections)
to train query and value adapters through the frozen decoder.

## More examples

- [Coding tools and edits](doc/coding.md) covers a Qwen3-8B coding worker,
  verified source predictions and training on repository conventions.
- [Flash GGUFs](doc/flash.md) run on CPU, CUDA and Radeon HIP with a
  default memory estimate limit of 32 GB. See [Radeon checks](doc/radeon.md),
  [GPT-OSS on M1 Max](doc/gpt-oss.md) and [Qwen4 on Jetson AGX Thor](doc/qwen4.md).
- [OpenAI tool calls](doc/gpu.md#tool-calls) include [dense Qwen3 GGUF](etc/gpu/qwen3-gguf.toml)
  and [native Inkling](etc/gpu/inkling-native.toml). Download SC117 Inkling 2
  Mini SQ15 with `./cfllm pull inkling:sq15` (14.35 GB), then run
  `./cfllm inkling --cuda MODEL PROMPT` or use `--hip`. See [tokenizer setup](doc/radeon.md).
- [Benchmark](doc/testing.md#benchmark-generation) with
  `./cfllm bench -n 11 --repeat 3 etc/gguf.toml 'Once upon a time'`.
- Run `./cfllm -h` for commands and environment variables, `./cfllm help run`
  for argument examples, `./cfllm help options` for flags, `./cfllm help env`
  for variable descriptions or `./cfllm help all` for both.

[Getting started](doc/getting-started.md) · [API guide](doc/api.md) · [All documentation](doc/README.md)
