#!/bin/sh
# Opt-in. Uses pinned downloads (~4 GB total) and a CUDA device.
set -eu
prompt='What is the capital of France?'
for name in bonsai:8b bitnet:2b falcon-e:1b falcon-e:3b; do
    file=$(./cfllm pull "$name")
    case "$name" in
        bonsai:8b) ./cfllm inspect "$file" | grep 'Q1_0=254' ;;
        *)
            ./cfllm inspect "$file" | grep 'I2_S='
            ./build/flash-token-test "$file"
            ;;
    esac
    ./build/flash-parity-test "$file"
    cpu=$(./cfllm --cpu -n 10 run "$file" "$prompt")
    gpu=$(./cfllm --cuda -n 10 run "$file" "$prompt")
    if [ "$cpu" != "$gpu" ]; then
        printf '%s CPU and CUDA answers differ\n%s\n%s\n' "$name" "$cpu" "$gpu" >&2
        exit 1
    fi
    printf '%s %s\n' "$name" "$cpu" | grep 'Paris'
done
