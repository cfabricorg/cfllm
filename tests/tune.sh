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
device=${1:---cpu}
PATH="" ./cfllm prepare stories - --profile "$profile" <"$tmp/train" >"$tmp/stats"
grep -q '"rows":1,"turns":1,"tokens":[0-9]*,"targets":5,"max_tokens":' "$tmp/stats"
awk 'BEGIN { for (i=0;i<600;i++) printf "z" }' >"$tmp/long"
sed "s/p8 4/$(cat "$tmp/long")/" "$tmp/train" >"$tmp/overflow"
fail_if_accepted ./cfllm prepare stories "$tmp/overflow" --profile "$profile"
./cfllm tune "$profile" "$tmp/train" "$tmp/first" --epochs 25 --eval "$tmp/eval" >"$tmp/report"
grep -q '"targets":5,"epochs":25,"steps":25' "$tmp/report"
grep -q '"eval_targets":5,"eval_loss":' "$tmp/report"
./cfllm tune "$profile" - "$tmp/resumed" --epochs 25 --resume "$tmp/first" <"$tmp/train"
./cfllm tune "$profile" "$tmp/train" "$tmp/full" --epochs 50
cmp "$tmp/full" "$tmp/resumed"
printf 'Print four bytes as hex\np8 4\n' >"$tmp/expected"
prompt='Print four bytes as hex
'
./cfllm "$device" -q -n 8 --adapter "$tmp/full" run "$profile" "$prompt" >"$tmp/result"
cmp "$tmp/expected" "$tmp/result"
./cfllm -q -n 8 run "$profile" "$prompt" >"$tmp/base"
if cmp -s "$tmp/expected" "$tmp/base"; then exit 1; fi
for i in 1 2 3 4 5 6 7; do cat "$tmp/train"; done >"$tmp/batch"
./cfllm tune "$profile" "$tmp/batch" "$tmp/batched" | grep -q '"targets":35,"epochs":1,"steps":2'
fail_if_accepted ./cfllm tune "$profile" "$tmp/eval" "$tmp/bad" --resume "$tmp/full"
fail_if_accepted ./cfllm tune "$profile" "$tmp/train" "$tmp/full"
cmp "$tmp/full" "$tmp/resumed"
fail_if_accepted ./cfllm --adapter "$tmp/train" run "$profile" hi
fail_if_accepted ./cfllm --cuda --adapter "$tmp/full" run etc/qwen4.toml hi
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
# Direct chat tuning must match explicit assistant-only targets, including EOS.
tail -1 tests/data/qwen3.jsonl >"$tmp/chat"
PATH="" ./cfllm prepare stories "$tmp/chat" >"$tmp/rendered"
test "$(wc -l <"$tmp/rendered")" -eq 2
head -1 "$tmp/rendered" | grep -q 'p8 2'
if head -1 "$tmp/rendered" | grep -q ff00; then exit 1; fi
tail -1 "$tmp/rendered" | grep -Fq 'T:ff00\u000aA:'
PATH="" ./cfllm tune "$profile" "$tmp/chat" "$tmp/direct" --eval "$tmp/chat" >"$tmp/report"
grep -q '"turns":2,"calls":1,"results":1,.*"eval_targets":' "$tmp/report"
./cfllm tune "$profile" "$tmp/rendered" "$tmp/expanded"
cmp "$tmp/direct" "$tmp/expanded"
sed 's/"content":"ff00"}/"content":"different observation"}/1' "$tmp/chat" >"$tmp/changed"
fail_if_accepted ./cfllm tune "$profile" "$tmp/changed" "$tmp/bad" --resume "$tmp/direct"
./cfllm tune "$profile" "$tmp/changed" "$tmp/new" >"$tmp/report2"
for path in report report2; do
    cut -d, -f2 "$tmp/$path" >"$tmp/$path.count"
done
cmp "$tmp/report.count" "$tmp/report2.count"
if cmp -s "$tmp/direct" "$tmp/new"; then exit 1; fi
echo "Stories target masking, adapter replay, deterministic resume and rejection tests passed"
# A deliberate one-row overfit gives a positive control for exact greedy turns.
./cfllm tune "$profile" "$tmp/chat" "$tmp/overfit" --eval "$tmp/chat" --epochs 100 >"$tmp/exact"
grep -q '"eval_turns":2,"eval_calls":1,"eval_exact_turns":2,"eval_exact_call_turns":1' "$tmp/exact"
prompt='F:r2cmd
U:Bytes?
A:'
call='Check.
{"name":"r2cmd","arguments":{"command":"p8 2"}}'
for turn in call answer; do
    if test "$turn" = call; then
        target=$call
    else
        prompt="$prompt$call
T:ff00
A:"
        target=ff00
    fi
    printf '%s%s\n' "$prompt" "$target" >"$tmp/expected"
    ./cfllm "$device" -q -n 100 --adapter "$tmp/overfit" run "$profile" "$prompt" >"$tmp/actual"
    cmp "$tmp/expected" "$tmp/actual"
done
echo "Exact assistant and function-call counts matched greedy continuation"
