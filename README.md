# CFLLM

**Local language models for your terminal and your apps.**

Run a prompt from the command line or serve an OpenAI-compatible chat API
with streaming, tool calls, and structured JSON. Local profiles keep your
prompts on your machine.

CFLLM pairs a C server with [Chapel](https://chapel-lang.org/) kernels
compiled by [CFabric](https://github.com/lasarux/cfabric). Tested configurations
include [GPT-OSS 20B on Apple M1 Max](doc/gpt-oss.md) and
[Qwen4 on NVIDIA Jetson AGX Thor](doc/qwen4.md).

Run SC117 Inkling 2 Mini SQ15 directly with `./cfllm inkling --cuda MODEL PROMPT`
on NVIDIA or `./cfllm inkling --hip MODEL PROMPT` on Radeon RX 6800.
See [Inkling setup and verification](doc/radeon.md) for the tokenizer,
standalone chat server and CPU reference path.

For local Qwen3-8B NVFP4 and TinyStories experiments, see
[CPU inference, tool conversations and output adapter training](doc/tune.md).

## Try it on CPU

With [CFabric built in `../cfabric`](doc/getting-started.md#build-cfllm),
run the TinyStories demo from the repository root.

```sh
../cfabric/cfpkg build
make fetch-gguf
./cfllm -n 11 run etc/gguf.toml 'Once upon a time'
```

> Once upon a time, there was a little girl named Lily.

[Start a local server](doc/getting-started.md#serve-the-same-model) ·
[API guide](doc/api.md) · [All documentation](doc/README.md)
