#!/bin/sh
# End-to-end Qwen3 Q/V training, including model verification and evaluation.
set -eu
export LC_ALL=C
reuse=0
if [ "${1-}" = --reuse ]; then
    reuse=1
    shift
fi
if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 [--reuse] MODEL_DIR [CFLLM [REFERENCE_CFLLM]]" >&2
    exit 1
fi
model=$1
exe=${2:-./cfllm}
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT

# Keep function arguments in schema order. Vary location, horizon and unit
# on the held-out call without changing the common tool description.
jq -c '
    def forecast($city; $days; $unit):
        .messages[0].content = "Get the weather forecast for \($city) for the next \($days) days in \($unit). Use the provided tool." |
        .messages += [{role:"assistant", content:"", tool_calls:[{
            id:"call_1", type:"function", function:{name:"get_weather_forecast",
            arguments:{city:$city, unit:($unit|ascii_downcase), days:$days}}}]}] |
        .stop_at_eos = true;
    forecast("Paris"; 3; "Celsius"), forecast("Osaka"; 3; "Celsius"),
    forecast("Cape Town"; 4; "Fahrenheit")
' "$(dirname "$0")/../tests/data/gemma4-forecast.json" > "$tmp/all"
head -n 2 "$tmp/all" > "$tmp/train"
tail -n 1 "$tmp/all" > "$tmp/dev"

train() {
    name=$1
    binary=$2
    shift 2
    /usr/bin/time -f %e -o "$tmp/$name.seconds" "$binary" tune qwen3 "$model" \
        "$tmp/train" "$tmp/$name.adapter" --lora qv --layers 2 --rank 4 --alpha 8 \
        --lr 0.0002 --accum 2 --epochs 1 --threads 8 --eval "$tmp/dev" "$@" > "$tmp/$name.json"
    jq -er --arg mode "$name" --arg secs "$(cat "$tmp/$name.seconds")" '
        select(.turns == 2 and .epochs == 1 and .steps == 1 and .targets == 71 and .eval_targets == 37) |
        [$mode, $secs, .targets, .eval_targets, .initial_loss, .train_loss, .eval_loss] | @tsv
    ' "$tmp/$name.json"
}
printf 'mode\tseconds\ttargets\teval_targets\tinitial_loss\ttrain_loss\teval_loss\n'
benchmark() {
    backend=$1
    shift
    if [ "$reuse" -eq 1 ]; then
        train "$backend" "$exe" "$@" --prefix-cache "$tmp/$backend.cache"
        train "$backend-reused" "$exe" "$@" --prefix-cache "$tmp/$backend.cache"
        cmp "$tmp/$backend.adapter" "$tmp/$backend-reused.adapter"
        cmp "$tmp/$backend.json" "$tmp/$backend-reused.json"
    else
        train "$backend" "$exe" "$@"
    fi
}
benchmark cpu
if [ "$#" -eq 3 ]; then
    train reference "$3" --cuda --tensor-cores
fi
benchmark cuda --cuda --tensor-cores
awk 'NR==1 {cpu=$1} NR==2 {printf "CPU / CUDA %.2fx\n",cpu/$1}' "$tmp/cpu.seconds" "$tmp/cuda.seconds"
if [ "$#" -eq 3 ]; then
    cmp "$tmp/reference.adapter" "$tmp/cuda.adapter"
    cmp "$tmp/reference.json" "$tmp/cuda.json"
    awk 'NR==1 {old=$1} NR==2 {printf "Reference CUDA / CUDA %.2fx (identical adapter and report)\n",old/$1}' \
        "$tmp/reference.seconds" "$tmp/cuda.seconds"
fi
if [ "$reuse" -eq 1 ]; then
    for backend in cpu cuda; do
        awk -v mode="$backend" 'NR==1 {cold=$1} NR==2 {printf "%s cache fill / reuse %.2fx (identical adapter and report)\n",mode,cold/$1}' \
            "$tmp/$backend.seconds" "$tmp/$backend-reused.seconds"
    done
fi
