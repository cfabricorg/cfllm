#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d build/merge.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
cat >"$tmp/trace" <<'JSON'
{"audit":"omit","tools":[{"type":"function","function":{"name":"read","parameters":{"properties":{"at":{"type":"string"}},"required":["at"]}}}],"messages":[{"role":"system","content":"Use read."},{"role":"user","content":"Value?"},{"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":{"at":"1"}}}]},{"role":"tool","tool_call_id":"a","content":"12"},{"role":"assistant","content":"Check.","tool_calls":[{"id":"b","type":"function","function":{"name":"read","arguments":{"at":"2"}}}]},{"role":"tool","tool_call_id":"b","content":"13"},{"role":"assistant","content":"12 and 13"}]}
JSON
PATH="" ./cfllm merge tests/data/qwen3.jsonl - <"$tmp/trace" >"$tmp/all" 2>"$tmp/stats"
grep -q '"rows":3,"turns":6,"calls":3,"results":3' "$tmp/stats"
if grep -q 'audit' "$tmp/all"; then exit 1; fi
./cfllm merge "$tmp/all" >"$tmp/again"
cmp "$tmp/all" "$tmp/again"
sed 's/,{"role":"tool".*/]}/' "$tmp/trace" | ./cfllm merge - >"$tmp/selection"
for change in 's/"b"/"a"/g' 's/"tool_call_id":"a"/"tool_call_id":"b"/' \
              's/"at":"1"/"at":1/' 's/"at":"1"//' 's/,"tool_calls":\[{"id":"a".*/]}/' \
              's/,{"role":"assistant","content":"12 and 13".*/]}/' \
              's/,{"role":"tool","tool_call_id":"b".*/]}/'; do
    sed "$change" "$tmp/trace" >"$tmp/invalid"
    if ./cfllm merge "$tmp/invalid" >"$tmp/out" 2>"$tmp/error"; then exit 1; fi
    grep -q 'invalid:1:' "$tmp/error"
done
echo "Native training merge, normalization and tool history validation passed"
