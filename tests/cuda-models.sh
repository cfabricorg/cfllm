#!/bin/sh
# Real local checkpoints, one resident model at a time. Never download in tests.
set -eu
cd "$(dirname "$0")/.."
qwen3=${1:?pass the local Qwen3-8B directory}
gemma=${2:?pass the Gemma 4 31B GGUF}
gpt=${3:-etc/gptoss.toml}
tmp=$(mktemp -d build/cuda-models.XXXXXX)
trap 'rm -rf "$tmp"' EXIT

generate() {
    backend=$1
    expected=$2
    shift 2
    if ! PATH="" ./cfllm --cuda "$@" >"$tmp/out" 2>"$tmp/log" ||
        ! grep -Fq "$backend" "$tmp/log" || ! grep -Fq "$expected" "$tmp/out"; then
        printf 'CUDA check failed for %s\n' "$*" >&2
        cat "$tmp/log" "$tmp/out" >&2
        exit 1
    fi
    printf '%s passed\n' "$backend"
}

for model in etc/stories.toml etc/gguf.toml build/models/stories260K.bin \
             build/models/stories260K.gguf build/models/stories260K.safetensors; do
    generate 'TinyStories FP32 on CUDA' 'Once upon a time, there was a' -n 4 run "$model" 'Once upon a time'
done
prompt='The capital of France is'
generate 'Qwen3 CUDA' Paris -n 2 run qwen3 "$qwen3" --raw "$prompt"
# The separate Qwen3 parser must accept the same leading options.
PATH="" ./cfllm --cuda -q -n 2 run qwen3 "$qwen3" --raw "$prompt" >"$tmp/quiet" 2>"$tmp/log" || {
    cat "$tmp/log" >&2
    exit 1
}
cmp "$tmp/out" "$tmp/quiet"
test ! -s "$tmp/log"
for profile in etc/qwen4.toml etc/qwen4-exuo.toml; do
    generate 'Qwen4 CUDA' Paris -n 3 run "$profile" "$prompt"
done
prompt='What is 2+2? Answer with one digit.'
generate 'Gemma 4 31B on CUDA' 4 -n 2 run "$gemma" "$prompt"
generate 'GPT-OSS 20B CUDA' 4 -n 4 run "$gpt" "$prompt"
