# Recommended local models

Start with `./cfllm pull --list` to see the pinned downloads and which are
already cached. Each shortcut also works in `inspect`, `run` and `chat`.
Use a local path or a direct GGUF URL in its place for another export.
See [model files](getting-started.md#model-files) for supported layouts.

## What to try

| Shortcut | File (GB) | Use it for |
|---|---:|---|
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
