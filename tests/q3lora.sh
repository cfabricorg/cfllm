#!/bin/sh
# Optional Qwen3-8B integration test. Use only a local checkpoint.
set -eu
model=${1:?pass the local Qwen3-8B directory}
tmp=$(mktemp -d build/q3lora.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
reject() {
    if "$@" >"$tmp/out" 2>"$tmp/error"; then echo "Unexpected success: $*" >&2; exit 1; fi
    test ! -s "$tmp/out"
}
printf '%s\n' '{"messages":[{"role":"user","content":"Say hi."},{"role":"assistant","content":"Hi."}]}' >"$tmp/pair"
sed 's/Hi\./Hey there!/' "$tmp/pair" >"$tmp/other"
cat "$tmp/pair" "$tmp/other" >"$tmp/train"
for option in '--rank 0' '--rank 129' '--alpha NaN' '--lr 0' '--layers 37' '--accum 0' '--lr 1e5'; do
    reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" --lora qv $option
done
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" --lora head --rank 3
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" --lora head --prefix-cache "$tmp/cache"
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" --lora qv --prefix-cache "$tmp/bad"
test ! -f "$tmp/bad"
# Unequal target counts, a partial batch and a non-unit low-rank scale.
set -- --lora qv --layers 2 --rank 3 --alpha 6 --lr 1e-3 --accum 3 --threads 12
PATH="" ./cfllm tune qwen3 "$model" - "$tmp/one" "$@" --prefix-cache "$tmp/cache" <"$tmp/train" >"$tmp/first" 2>"$tmp/log"
grep -q 'Saved Qwen3 prefix cache' "$tmp/log"
test -s "$tmp/cache"
grep -q '"module":"qv","rank":3,"layers":2,"parameters":79872,"alpha":6,' "$tmp/first"
grep -q '"accum":3,"rows":2,"turns":2,' "$tmp/first"
grep -q '"epochs":1,"steps":1,' "$tmp/first"
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/one" "$@"
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" --resume "$tmp/one" --rank 4
reject ./cfllm tune qwen3 "$model" "$tmp/pair" "$tmp/bad" --resume "$tmp/one"
test ! -f "$tmp/bad"
./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/two" --resume "$tmp/one" --threads 8 --prefix-cache "$tmp/cache" >"$tmp/resumed" 2>"$tmp/log"
grep -q 'Reused Qwen3 prefix cache' "$tmp/log"
# Neither a changed dataset, an added eval set nor damaged bytes may be
# silently reused or overwrite the user's file.
cp "$tmp/cache" "$tmp/original"
reject ./cfllm tune qwen3 "$model" "$tmp/pair" "$tmp/bad" "$@" --prefix-cache "$tmp/cache"
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" "$@" --prefix-cache "$tmp/cache" --eval "$tmp/pair"
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" --lora qv --layers 1 --prefix-cache "$tmp/cache"
cmp "$tmp/cache" "$tmp/original"
printf x >>"$tmp/cache"
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" "$@" --prefix-cache "$tmp/cache"
head -c 100 "$tmp/original" >"$tmp/cache"
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/bad" "$@" --prefix-cache "$tmp/cache"
test ! -f "$tmp/bad"
./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/full" "$@" --epochs 2 --eval "$tmp/pair" >"$tmp/report"
cmp "$tmp/two" "$tmp/full"
grep -q '"epochs":2,"steps":2,' "$tmp/report"
awk -F'[,{}]' '{
    for(i=1;i<=NF;i++) if ($i ~ /loss"/) {
        split($i,f,":")
        if (f[2] !~ /^[0-9]+[.][0-9]+$/) exit 1
        loss[f[1]]=f[2]+0
        n++
    }
} END { if(n!=4 || loss["\"train_loss\""]>=loss["\"initial_loss\""]) exit 1 }' "$tmp/report"
PATH="" ./cfllm eval qwen3 "$model" - --adapter "$tmp/full" --threads 12 <"$tmp/pair" >"$tmp/score"
initial=$(sed -n 's/.*"initial_eval_loss":\([0-9.]*\),.*/\1/p' "$tmp/report")
final=$(sed -n 's/.*"eval_loss":\([0-9.]*\),.*/\1/p' "$tmp/report")
grep -Fq "\"base\":{\"loss\":$initial," "$tmp/score"
grep -Fq "\"adapter\":{\"loss\":$final," "$tmp/score"
test "$initial" != "$final"
./cfllm run qwen3 "$model" --threads 12 --adapter "$tmp/full" -n 1 'Say hi.' >"$tmp/result"
test -s "$tmp/result"
printf x >>"$tmp/two"
reject ./cfllm run qwen3 "$model" --adapter "$tmp/two" -n 1 'Say hi.'
printf x | dd of="$tmp/full" bs=1 seek=2200 conv=notrunc 2>/dev/null
reject ./cfllm eval qwen3 "$model" "$tmp/train" --adapter "$tmp/full"
echo "Q/V loss, scaled factors, accumulation, resume, evaluation and validation passed"
