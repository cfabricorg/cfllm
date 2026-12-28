#!/bin/sh
# The full snapshot has a trained MTP layer. Exuo has no MTP tensors.
set -eu
cd "$(dirname "$0")/.."
device=${1:---cuda}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
sed 's/^dflash = true$/mtp = true/' etc/qwen4.toml >"$dir/mtp.toml"
if ./cfllm --mtp --dflash -n 1 run etc/qwen4.toml hi 2>"$dir/err"; then exit 1; fi
grep -q 'either --mtp or --dflash' "$dir/err"
if ./cfllm "$device" --mtp -n 1 run etc/qwen4-exuo.toml hi 2>"$dir/err"; then exit 1; fi
grep -q 'MTP requires' "$dir/err"
compare() {
    ./cfllm "$device" --no-mtp -n "$1" run "$dir/mtp.toml" "$2" >"$dir/target" 2>"$dir/base"
    if grep -q '^MTP blocks=' "$dir/base"; then exit 1; fi
    ./cfllm "$device" -n "$1" run "$dir/mtp.toml" "$2" >"$dir/predicted" 2>"$dir/log" || {
        cat "$dir/log" >&2
        exit 1
    }
    cat "$dir/base" "$dir/log" >&2
    cmp "$dir/target" "$dir/predicted"
    if [ "$1" -gt 2 ]; then
        grep -Eq '^MTP blocks=[1-9]' "$dir/log"
    elif grep -q '^MTP blocks=' "$dir/log"; then exit 1; fi
}
compare 2 'The capital of France is'
compare 16 'def fibonacci(n):'
grep -Eq 'accepted=[1-9]' "$dir/log"
compare 24 'One surprising thing about a warm ocean is'
grep -Eq 'corrections=[1-9]' "$dir/log"
echo 'MTP greedy parity, short tails, corrections and profile overrides passed'
