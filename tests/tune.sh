#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d build/tune.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
fail_if_accepted() {
    if "$@" >"$tmp/stdout" 2>"$tmp/stderr"; then
        echo "Unexpected success: $*" >&2
        exit 1
    fi
}
printf '%s\n' '{"messages":[{"role":"user","content":"Print four bytes as hex\n"},{"role":"assistant","content":"p8 4"}]}' >"$tmp/train"
echo '{"messages":[{"role":"user","content":"Show two bytes in hex"},{"role":"assistant","content":"p8 2"}]}' >"$tmp/eval"
profile=etc/stories.toml
./cfllm tune "$profile" "$tmp/train" "$tmp/first" --epochs 25 --eval "$tmp/eval" >"$tmp/report"
grep -q '"targets":5,"epochs":25,"steps":25' "$tmp/report"
grep -q '"eval_targets":5,"eval_loss":' "$tmp/report"
./cfllm tune "$profile" - "$tmp/resumed" --epochs 25 --resume "$tmp/first" <"$tmp/train"
./cfllm tune "$profile" "$tmp/train" "$tmp/full" --epochs 50
cmp "$tmp/full" "$tmp/resumed"
printf 'Print four bytes as hex\np8 4\n' >"$tmp/expected"
prompt='Print four bytes as hex
'
./cfllm -q -n 8 --adapter "$tmp/full" run "$profile" "$prompt" >"$tmp/result"
cmp "$tmp/expected" "$tmp/result"
./cfllm -q -n 8 run "$profile" "$prompt" >"$tmp/base"
if cmp -s "$tmp/expected" "$tmp/base"; then exit 1; fi
for i in 1 2 3 4 5 6 7; do cat "$tmp/train"; done >"$tmp/batch"
./cfllm tune "$profile" "$tmp/batch" "$tmp/batched" | grep -q '"targets":35,"epochs":1,"steps":2'
fail_if_accepted ./cfllm tune "$profile" "$tmp/eval" "$tmp/bad" --resume "$tmp/full"
fail_if_accepted ./cfllm tune "$profile" "$tmp/train" "$tmp/full"
cmp "$tmp/full" "$tmp/resumed"
fail_if_accepted ./cfllm --adapter "$tmp/train" run "$profile" hi
fail_if_accepted ./cfllm --cuda --adapter "$tmp/full" run "$profile" hi
fail_if_accepted ./cfllm tune etc/qwen4.toml "$tmp/train" "$tmp/bad"
fail_if_accepted ./cfllm tune "$profile" "$tmp/train" "$tmp/bad" --epochs 0
for row in '{}' 'not JSON' '{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":" "}]}' \
    '{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b","tool_calls":[{}]}]}' ; do
    printf '%s\n' "$row" >"$tmp/invalid"
    fail_if_accepted ./cfllm tune "$profile" "$tmp/invalid" "$tmp/bad"
done
printf '{"messages":[{"role":"user","content":"%0512d"},{"role":"assistant","content":"hello"}]}\n' 0 >"$tmp/invalid"
fail_if_accepted ./cfllm tune "$profile" "$tmp/invalid" "$tmp/bad"
test ! -e "$tmp/bad"
echo "Stories target masking, adapter replay, deterministic resume and rejection tests passed"
