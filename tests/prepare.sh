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
# Remove the final label. Inference after the observation must reproduce
# the precise supervised prefix, including the empty thinking section.
sed 's/,{"role":"assistant","content":"ff00"}\]}/]}/' tests/data/qwen3.jsonl | tail -1 >"$tmp/prompt"
./cfllm prepare qwen3 "$model" "$tmp/prompt" --prompt >"$tmp/input"
tail -1 "$tmp/actual" | awk -F, '{
    split($3, pair, ":")
    printf "{%s", $4
    for (i=5;i<=pair[2]+3;i++) printf ",%s",$i
    print "]}"
}' >"$tmp/expected"
cmp "$tmp/expected" "$tmp/input"
if ./cfllm prepare qwen3 "$model" tests/data/qwen3.jsonl --prompt 2>/dev/null; then exit 1; fi
if ./cfllm prepare qwen3 "$model" "$tmp/prompt" --tokens 2>/dev/null; then exit 1; fi
echo "Qwen3 inference prefix matches the training mask after tool feedback"
# Distilled answers end where serving stops. Prompt IDs (including the
# separator after a historical call) and original SFT rows stay unchanged.
sed 's/^{/{"stop_at_eos":true,/' tests/data/qwen3.jsonl >"$tmp/teacher"
./cfllm prepare qwen3 "$model" "$tmp/teacher" --tokens >"$tmp/distilled"
sed 's/,151645,198\]}$/,151645]}/' "$tmp/actual" >"$tmp/want"
cmp "$tmp/want" "$tmp/distilled"
echo "Distilled Qwen3 targets end on the stop token"
