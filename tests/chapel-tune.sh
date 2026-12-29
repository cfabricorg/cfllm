#!/bin/sh
# Exercise native CUDA search and offline replay without installing a profile.
set -eu
cf=$1
out=$(mktemp -d "$2/chapel-tune.XXXXXX")
trap 'rm -rf "$out"' EXIT

check_projection() {
    name=$1
    shift
    source=src/kernels/gpt_$name.chpl
    "$cf" --gpu=cuda --gpu-auto-loop --gpu-tune --gpu-rows=257 --gpu-cols=2880 \
        --gpu-repeats=5 --gpu-cache="$out" --gpu-profile-out="$out/$name.json" \
        "$@" -o "$out/$name.ptx" "$source"
    "$cf" --gpu=cuda --gpu-auto-loop --gpu-profile="$out/$name.json" \
        -o "$out/$name-replay.ptx" "$source"
    cmp "$out/$name.ptx" "$out/$name-replay.ptx"
}

check_projection vocab --gpu-schedule=warp -sweightFormat=BF16
check_projection batch --gpu-batch=4
