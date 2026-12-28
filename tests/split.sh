#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d build/split.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
cat >"$tmp/input" <<'DATA'
{"messages":[{"role":"user","content":"First?"},{"role":"assistant","content":"text"}]}
{"messages":[{"role":"user","content":"FIRST!"},{"role":"assistant","content":"p8 2"}]}
{"tools":[{"type":"function","function":{"name":"read"}}],"messages":[{"role":"user","content":"Two bytes?"},{"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":{"command":"p8 2"}}}]}]}
{"messages":[{"role":"user","content":"Different"},{"role":"assistant","content":"other"}]}
DATA
PATH="" ./cfllm split - "$tmp/train" "$tmp/dev" --percent 25 <"$tmp/input" >"$tmp/report"
grep -q '"groups":2,"train_rows":3,"eval_rows":1' "$tmp/report"
cat "$tmp/train" "$tmp/dev" | cmp - "$tmp/input"
./cfllm split "$tmp/input" "$tmp/train2" "$tmp/dev2" --seed 42 --percent 25 >"$tmp/repeat"
cmp "$tmp/report" "$tmp/repeat"
cmp "$tmp/train" "$tmp/train2"
cmp "$tmp/dev" "$tmp/dev2"
reject() {
    if ./cfllm split "$@" >"$tmp/log" 2>&1; then exit 1; fi
    test ! -f "$tmp/bad"
}
reject "$tmp/input" "$tmp/bad" "$tmp/dev"
cmp "$tmp/dev" "$tmp/dev2"
reject "$tmp/train" "$tmp/bad" "$tmp/new"
reject "$tmp/input" "$tmp/bad" "$tmp/new" --percent 100
printf '{}\n' >>"$tmp/input"
reject "$tmp/input" "$tmp/bad" "$tmp/new"
./cfllm split tests/data/qwen3.jsonl "$tmp/a" "$tmp/b" >"$tmp/report"
grep -q '"groups":2,"train_rows":1,"eval_rows":1' "$tmp/report"
echo 'Group splitting, conversation integrity, repeatability and rejection checks passed'
