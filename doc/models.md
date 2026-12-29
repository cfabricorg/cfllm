# Recommended local models

Use `./cfllm list` for installed files and `./cfllm search` for recommended
Hugging Face GGUFs. Search matches all terms, ignoring case, against the
shortcut and source URL. Try `./cfllm search ggml-org` or
`./cfllm search qwen Q4_K_M --json`. Results come from the bundled catalog
and include cached downloads. Check the backend requirements before pulling.
Use `./cfllm pull --list` for all shortcuts including companion files.
Use a local path or a direct GGUF URL in its place for another export.
See [model files](getting-started.md#model-files) for supported layouts.

## What to try

| Shortcut | File (GB) | Use it for |
|---|---:|---|
| [gpt-oss:20b](gpt-oss.md) | 12.11 | Native Metal, CUDA or HIP chat with MXFP4 experts |
| [glm-4.7-flash](flash.md) | 18.31 | General chat and coding with routed experts on a 32 GB machine |
| [gemma4:31b](getting-started.md#gemma-4-31b) | 18.32 | Dense model baseline for comparing quality and speed |
| [deepseek-v4-distill:9b](https://huggingface.co/Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash-GGUF) | 5.63 | A community Qwen3.5 student trained on DeepSeek answers |
| [qwen3-coder:30b](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF) | 18.56 | Code generation with Qwen3 MoE and about 3B active parameters |
| [falcon-e:1b](https://huggingface.co/tiiuae/Falcon-E-1B-Instruct-GGUF) | 0.67 | Smallest ternary chat experiment |
| [falcon-e:3b](https://huggingface.co/tiiuae/Falcon-E-3B-Instruct-GGUF) | 1.00 | Compare model size at the same ternary precision |
| [bitnet:2b](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf) | 1.19 | Microsoft's native ternary model with a 4096-token context |
| [bonsai:8b](https://huggingface.co/prism-ml/Bonsai-8B-gguf) | 1.16 | Binary Qwen3 weights including the embedding and vocabulary head |

Sizes are decimal GB for the pinned files alone. Allow for the OS, model
state, GPU buffers and the key/value cache. On shared-memory machines, CPU
and GPU allocations draw on the same RAM. Start at 4096 tokens and check
the estimate before increasing context. The two Qwen community exports
above have had their GGUF directories checked only.

```sh
./cfllm inspect glm-4.7-flash
./cfllm --cuda -n 128 run glm-4.7-flash "Write a C function to reverse a list."
```

`-n` limits the number of generated tokens. The context must fit both the
prompt (including chat formatting) and the response. See [benchmarking](testing.md#benchmark-generation)
for separating prompt processing from generation.

## Run a low-bit model

```sh
./cfllm inspect bitnet:2b
./cfllm --cuda -n 64 run bitnet:2b "Explain the difference between RAM and disk."
./cfllm --cpu -n 64 run falcon-e:1b "Explain how a lever works."
./cfllm --cuda chat bonsai:8b
```

All four low-bit shortcuts have been run on CPU and CUDA. The pinned
GGUFs include the tokenizer. CFLLM uses the publisher's role markers for
each model and limits the default context to the smaller of 8192 and the
model maximum. For example, use `-c 4096` or less for BitNet. With a local
file, look for `Q1_0` or `I2_S` in the output of `inspect`.

| Model | Default context | Estimated GB | CUDA decode (tokens/s) | Prompt time (ms) |
|---|---:|---:|---:|---:|
| Falcon-E 1B | 8192 | 4.87 | 52.9 | 261 |
| Falcon-E 3B | 8192 | 5.27 | 31.1 | 432 |
| BitNet 2B | 4096 | 5.50 | 36.4 | 295 |
| Bonsai 8B | 8192 | 6.37 | 34.3 | 543 |

The memory estimates include one worker, the packed file, FP16 cache and
a 4 GB reserve. They are planning figures. Timings are medians of three
short runs on a shared NVIDIA Jetson AGX Thor, with a warmup and automatic
speculation enabled. Prompt time excludes model loading. Token counts
differ by tokenizer. Other jobs shared the GPU, so expect variation.
Each run of a given model produced the same output hash.

```sh
for model in falcon-e:1b falcon-e:3b bitnet:2b bonsai:8b; do
    ./cfllm bench --cuda --warmup --repeat 3 -n 24 "$model" \
        "List the first ten planets and dwarf planets in our Solar System."
done
```

### Ready-to-run profiles

| Shortcut | TOML file | HTTP port |
|---|---|---:|
| `bitnet:2b` | [etc/bitnet-2b.toml](../etc/bitnet-2b.toml) | 8192 |
| `bonsai:8b` | [etc/bonsai-8b.toml](../etc/bonsai-8b.toml) | 8193 |
| `falcon-e:1b` | [etc/falcon-e-1b.toml](../etc/falcon-e-1b.toml) | 8194 |
| `falcon-e:3b` | [etc/falcon-e-3b.toml](../etc/falcon-e-3b.toml) | 8195 |

Each profile selects the device automatically and defaults to one worker
with greedy decoding. Override it with `--cpu` or `--cuda`. For example,
run `./cfllm --cuda chat etc/bonsai-8b.toml`, or start a two-worker
server with `./cfllm serve bitnet:2b -j 2`. Workers share packed weights
and keep separate caches. Use `flash` as the HTTP model ID on each server.
The [router](router.md) accepts all four shortcuts under a local provider
and keeps their public names distinct, such as `local::bitnet:2b`.

`make check-lowbit-real` downloads any missing pins (about 4 GB in total)
and requires CUDA. It checks CPU and CUDA answers, ternary tokenizer IDs,
four-position logits, graph replay and cache rollback. For offline fixtures
without model files, use `make check`. The GPU kernel tests in
`make check-flash-cuda` also work without model files.

## DeepSeek V4 Flash on 64 GB

Try the 9B student first. It uses the Qwen3.5 decoder and has different
weights and capabilities from its teacher. The full [0731 IQ1_S release](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF/tree/main/UD-IQ1_S)
needs about 82.5 GB just for its shards. Only a subset of experts runs per
token, but the model needs access to all experts. A [pruned variant](https://huggingface.co/siendsi/DeepSeek-V4-Flash-160t2-UD-IQ1_S/tree/main)
drops experts to reach about 54 GB. CFLLM still needs the DeepSeek V4
decoder, split-file loading and IQ1_S support to run these exports.

## Binary weights, ternary weights and training

Bonsai Q1_0 stores 128 signs and one FP16 scale in 18 bytes, or 1.125 bits
per weight. BitNet and Falcon-E I2_S store three values (−1, 0, +1) in
two-bit codes with a scale per matrix. The 1.58 figure is log₂(3).
The I2_S loader accepts the pinned BitNet and Falcon-E layouts with
128-column groups. Other layouts such as TQ1_0, IQ1_S and BitNet TL1/TL2
need their own decoders. Use full CUDA for GPU ternary projections.
Staged CUDA runs those projections on the CPU and the FP16 head on CUDA.

Their FP16 vocabulary projections can account for a large fraction of the
bytes read during generation. A smaller download alone cannot predict
tokens per second.

These GGUFs are inference exports. For training, keep higher-precision
master weights and quantize in the forward pass with a straight-through
gradient estimator. Start with [BitNet BF16](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-bf16)
or the [Falcon-E training instructions](https://huggingface.co/tiiuae/Falcon-E-1B-Instruct).
Budget separately for gradients, optimizer state and activations.
CFLLM's [training tools](tune.md) do not implement binary or ternary
quantization-aware training.
