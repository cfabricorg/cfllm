#!/bin/sh
# Optional end-to-end check with the real dense 31B instruction checkpoint.
set -eu
model=${1:?pass the path to the Gemma 4 31B Q4_K_M GGUF}
device=${2:---cpu}
tmp=$(mktemp -d build/gemma4.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
case "$model" in
    /*) path=$model ;;
    *) path=$PWD/$model ;;
esac
ln -s "$path" "$tmp/weights"
PATH="" ./cfllm inspect "$tmp/weights" | grep -q '^architecture=gemma4 '
if PATH="" ./cfllm --metal run "$model" hi >"$tmp/out" 2>"$tmp/error"; then exit 1; fi
grep -q 'supports --cpu' "$tmp/error"
if PATH="" ./cfllm "$device" -c 1024 -n 1025 run "$model" hi >"$tmp/out" 2>"$tmp/error"; then exit 1; fi
grep -q 'context limit' "$tmp/error"
if [ "$device" = --cuda ]; then
    # Use an empty cache even when the caller installed the assistant.
    exe=$PWD/cfllm
    if (cd "$tmp" && PATH="" "$exe" --cuda --mtp -n 1 run ./weights hi) >"$tmp/out" 2>"$tmp/error"; then exit 1; fi
    grep -q 'pull gemma4:31b-assistant' "$tmp/error"
    if PATH="" ./cfllm --cuda --mtp --no-tensor-cores -n 1 run "$model" hi >"$tmp/out" 2>"$tmp/error"; then exit 1; fi
    grep -q 'MTP requires CUDA Tensor Cores' "$tmp/error"
    # An explicit CUDA request must never silently run on CPU.
    if CUDA_VISIBLE_DEVICES="" PATH="" ./cfllm --cuda -n 1 run "$tmp/weights" hi >"$tmp/out" 2>"$tmp/error"; then exit 1; fi
    grep -q 'Gemma 4 CUDA generation failed' "$tmp/error"
    test ! -s "$tmp/out"
fi
PATH="" ./cfllm "$device" -q -n 2 run "$tmp/weights" 'What is 2+2? Answer with one digit.' >"$tmp/out" 2>"$tmp/error" || {
    cat "$tmp/error" >&2
    exit 1
}
test ! -s "$tmp/error"
printf '4\n' >"$tmp/want"
cmp "$tmp/out" "$tmp/want"
echo "Local Gemma 4 31B greedy prompt and stop token passed ($device)"
