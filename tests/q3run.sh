#!/bin/sh
set -eu
model=${1:?pass the local Qwen3-8B directory}
tmp=$(mktemp -d build/q3run.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
printf '%s\n' '{"messages":[{"role":"user","content":"What is 2+2? Answer with one digit."}]}' >"$tmp/input"
PATH="" ./cfllm run qwen3 "$model" --threads 12 -n 4 --chat - <"$tmp/input" >"$tmp/actual"
printf '%s\n' '{"role":"assistant","content":"4"}' >"$tmp/expected"
cmp "$tmp/expected" "$tmp/actual"
if ./cfllm run qwen3 "$model" -n 1 --chat tests/data/qwen3.jsonl >"$tmp/wrong" 2>/dev/null; then exit 1; fi
test ! -s "$tmp/wrong"
echo "Local greedy Qwen3 chat and incomplete-prompt rejection passed"
