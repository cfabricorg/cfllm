#!/bin/sh
# Optional real-checkpoint tests. Never download weights or invoke Python.
set -eu
model=${1:?pass the local Qwen3-8B directory}
tmp=$(mktemp -d build/q3tune.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
printf '%s\n' '{"messages":[{"role":"user","content":"Say hi."},{"role":"assistant","content":"Hi."}]}' >"$tmp/train"
sed 's/Hi\./Hey./' "$tmp/train" >"$tmp/other"
reject() {
    if "$@" >"$tmp/out" 2>"$tmp/error"; then echo "Unexpected success: $*" >&2; exit 1; fi
}
PATH="" ./cfllm tune qwen3 "$model" - "$tmp/one" --threads 12 <"$tmp/train" >"$tmp/stats"
grep -q '"module":"lm_head","rank":8,"rows":1,"turns":1,"calls":0,"results":0,' "$tmp/stats"
./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/two" --resume "$tmp/one" --threads 12
./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/full" --epochs 2 --threads 12 --eval "$tmp/other" >"$tmp/report"
grep -q '"epochs":2,"steps":2,' "$tmp/report"
grep -q '"eval_turns":1,' "$tmp/report"
# Validate the actual numeric report, including both final loss fields.
awk -F'[,{}]' '{
    for(i=1;i<=NF;i++) if ($i ~ /loss"/) {
        split($i,f,":")
        if (f[2] !~ /^[0-9]+[.][0-9]+$/) exit 1
        loss[f[1]]=f[2]+0
        n++
    }
} END { if(n!=4 || loss["\"train_loss\""]>=loss["\"initial_loss\""]) exit 1 }' "$tmp/report"
cmp "$tmp/two" "$tmp/full"
PATH="" ./cfllm eval qwen3 "$model" - --adapter "$tmp/full" --threads 12 <"$tmp/other" >"$tmp/score"
initial=$(sed -n 's/.*"initial_eval_loss":\([0-9.]*\),.*/\1/p' "$tmp/report")
final=$(sed -n 's/.*"eval_loss":\([0-9.]*\),.*/\1/p' "$tmp/report")
grep -Fq "\"base\":{\"loss\":$initial," "$tmp/score"
grep -Fq "\"adapter\":{\"loss\":$final," "$tmp/score"
./cfllm eval qwen3 "$model" "$tmp/other" --threads 12 >"$tmp/base"
sed 's/,"adapter":.*/}/' "$tmp/score" | cmp - "$tmp/base"
reject ./cfllm eval qwen3 "$model" "$tmp/other" --threads 0
reject ./cfllm tune qwen3 "$model" "$tmp/train" "$tmp/full"
reject ./cfllm tune qwen3 "$model" "$tmp/other" "$tmp/bad" --resume "$tmp/one" --threads 12
test ! -f "$tmp/bad"
./cfllm run qwen3 "$model" --threads 12 --adapter "$tmp/full" -n 1 'Say hi.' >"$tmp/result"
test -s "$tmp/result"
printf x >>"$tmp/two"
reject ./cfllm run qwen3 "$model" --adapter "$tmp/two" -n 1 'Say hi.'
echo "Qwen3 training, independent evaluation, deterministic resume and adapter validation passed"
