#!/bin/sh
# Use a local Qwen3 vocabulary. No checkpoint weights or inference server.
set -eu
model=${1:?pass the Qwen3 tokenizer directory}
tmp=$(mktemp -d build/prepare.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
PATH="" ./cfllm prepare qwen3 "$model" - --tokens <tests/data/qwen3.jsonl >"$tmp/actual"
cmp tests/data/qwen3-tokens.jsonl "$tmp/actual"
./cfllm prepare qwen3 "$model" tests/data/qwen3.jsonl | grep -q '"rows":2,"turns":3,'
for change in 's/"tool_call_id":"a"/"tool_call_id":"b"/' 's/"role":"tool"/"role":"assistant"/' \
              's/"type":"function"/"type":"other"/' 's/"arguments":{[^}]*}/"arguments":null/'; do
    sed "$change" tests/data/qwen3.jsonl >"$tmp/invalid"
    if ./cfllm prepare qwen3 "$model" "$tmp/invalid" 2>"$tmp/error"; then exit 1; fi
    grep -q 'invalid:2:' "$tmp/error"
done
echo "Qwen3 training token IDs, loss boundaries and invalid tool histories passed"
