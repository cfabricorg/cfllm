#!/bin/sh
# Requires the local Exuo target, tokenizer and matching DFlash2 weights.
# Run with --cuda on a coherent NVIDIA system, or --cpu for the CPU path.
set -eu
cd "$(dirname "$0")/.."
device=${1:---cpu}
profile=${2:-etc/qwen4-exuo.toml}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
compare() {
    ./cfllm "$device" -n "$1" run "$profile" "$2" >"$dir/base"
    ./cfllm "$device" --dflash -n "$1" run "$profile" "$2" >"$dir/spec" 2>"$dir/times"
    cat "$dir/times"
    cmp "$dir/base" "$dir/spec"
    grep -Eq 'DFlash2 blocks=[1-9]' "$dir/times"
}
compare 2 'The capital of France is'
compare 16 'def fibonacci(n):'
grep -Eq 'accepted=[1-9]' "$dir/times"
if [ "$device" = "--cuda" ]; then grep -Eq 'tiles=[1-9]' "$dir/times"; fi
echo "DFlash2 greedy parity passed"
