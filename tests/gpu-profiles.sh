#!/bin/sh
# Real local checkpoints, one model at a time. Preload the Gemma shortcut.
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
    --cuda|--hip) device=$1 ;;
    *) echo 'Use --cuda or --hip' >&2; exit 1 ;;
esac
run() {
    model=$1
    prompt=$2
    expected=$3
    echo "Testing $model $device" >&2
    answer=$(./cfllm "$device" -n 4 run "etc/gpu/$model.toml" "$prompt")
    case "$answer" in
        *"$expected"*) echo "$model passed" ;;
        *) printf 'Unexpected %s answer <%s>\n' "$model" "$answer" >&2; exit 1 ;;
    esac
}
run stories 'Once upon a time' 'Once upon a time, there was a'
run qwen4 'The capital of France is' Paris
for model in qwen3 gemma4 gptoss inkling; do
    run "$model" 'What is 2+2? Answer with one digit.' 4
done
