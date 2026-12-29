#!/bin/sh
# Requires the local Exuo target, tokenizer and matching DFlash2 weights.
# Run with --cuda on a coherent NVIDIA system, or --cpu for the CPU path.
set -eu
cd "$(dirname "$0")/.."
device=${1:---cpu}
profile=${2:-etc/qwen4-exuo.toml}
# Optional trailing generation flags must apply to both sides.
if [ "$#" -ge 2 ]; then shift 2; else set --; fi
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
compare() {
    limit=$1 prompt=$2
    shift 2
    ./cfllm "$device" "$@" --no-dflash -n "$limit" run "$profile" "$prompt" >"$dir/base"
    ./cfllm "$device" "$@" --dflash -n "$limit" run "$profile" "$prompt" >"$dir/spec" 2>"$dir/times" || {
        cat "$dir/times" >&2
        exit 1
    }
    cat "$dir/times"
    cmp "$dir/base" "$dir/spec"
    if [ "$device" = "--cuda" ]; then
        ./cfllm --auto "$@" -n "$limit" run "$profile" "$prompt" >"$dir/auto" 2>"$dir/setup"
        cmp "$dir/base" "$dir/auto"
        grep -q '^Auto device: CUDA' "$dir/setup"
        if [ "$limit" -le 4 ]; then
            grep -q '^Qwen4 setup: .*no draft model' "$dir/setup"
        else
            grep -Eq '^DFlash2 blocks=[1-9]' "$dir/setup"
        fi
    fi
    if [ "$device" = "--cuda" ] && [ "$limit" -le 4 ]; then
        if grep -q 'DFlash2 blocks=' "$dir/times"; then exit 1; fi
    else
        grep -Eq 'DFlash2 blocks=[1-9]' "$dir/times"
    fi
}
compare 2 'The capital of France is' "$@"
compare 16 'def fibonacci(n):' "$@"
grep -Eq 'accepted=[1-9]' "$dir/times"
if [ "$device" = "--cuda" ]; then grep -Eq 'tiles=[1-9]' "$dir/times"; fi
echo "DFlash2 greedy parity passed"
