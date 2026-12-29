#!/bin/sh
# Measure the exact packed mixer layouts used by cuda_hc_project. Require
# byte-identical offline replay before embedding either load strategy.
set -eu
cf=$1
build=$2
repeats=$3
src=src/kernels/cuda/tiled.chpl
profiles=$build/qwen4-profiles
mkdir -p "$profiles"
tmp=$(mktemp -d "$build/tile-search.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
device=
for shape in 8192x256 4096x2048 8192x2048 12288x2048; do
    rows=${shape%x*}
    cols=${shape#*x}
    for batch in 1 2 3 4 5 6 7 8; do
        name=$shape-$batch
        profile=$tmp/$name.json
        "$cf" --gpu=cuda --gpu-auto-loop --gpu-kernel=tiled --gpu-tensor-cores=packed \
            --gpu-inline-args --gpu-tune --gpu-rows="$rows" --gpu-cols="$cols" \
            --gpu-batch="$batch" --gpu-repeats="$repeats" --gpu-profile-out="$profile" \
            -o "$tmp/winner.ptx" "$src"
        "$cf" --gpu=cuda --gpu-auto-loop --gpu-kernel=tiled --gpu-profile="$profile" \
            -o "$tmp/replay.ptx" "$src"
        cmp "$tmp/winner.ptx" "$tmp/replay.ptx"
        fields=$(jq -er '
            select(.key.version==9 and .key.packedMma=="inline") |
            [.key.gpu.uuid, .key.gpu.driver, .selected] | @tsv' "$profile")
        set -- $fields
        if [ -z "$device" ]; then
            device=$1-$2
            printf '#define TILE_UUID "%s"\n#define TILE_DRIVER %s\n' "$1" "$2" >"$tmp/header"
        fi
        test "$device" = "$1-$2"
        threads=${3#*-}
        case $threads in 64|128|256) ;; *) exit 1 ;; esac
        case $3 in
            case0-*) scalar=0; cmp "$build/tiled.ptx" "$tmp/winner.ptx" ;;
            case1-*) scalar=1
                if [ -f "$tmp/tiled_scalar.ptx" ]; then
                    cmp "$tmp/tiled_scalar.ptx" "$tmp/winner.ptx"
                else
                    cp "$tmp/winner.ptx" "$tmp/tiled_scalar.ptx"
                fi ;;
            *) exit 1 ;;
        esac
        printf '    {%s,%s,%s,%s,%s},\n' "$rows" "$cols" "$batch" "$threads" "$scalar" >>"$tmp/shapes"
        mv "$profile" "$profiles/$name.json"
    done
done
if [ -f "$tmp/tiled_scalar.ptx" ]; then
    "$build/embed-ptx" "$tmp/tiled_scalar.ptx" >>"$tmp/header"
fi
echo 'static const TileChoice tile_choices[] = {' >>"$tmp/header"
cat "$tmp/shapes" >>"$tmp/header"
echo '};' >>"$tmp/header"
# Use the provisional projection choices to measure the complete mixer.
# Publish the header only after both paths agree at every token width.
mv "$tmp/header" "$tmp/qwen4-tuned.h"
"$cf" --grow-buffers -DCFLLM_TUNED -DCFLLM_MEASURE_MIXER -I"$tmp" -I"$build" \
    --link -o "$tmp/tune-mixer" tools/tune-mixer.c src/kernels/cuda.c
unset CFLLM_DISABLE_TILE_PROFILE CFLLM_CUDA_ROUTE
"$tmp/tune-mixer" >"$tmp/mixer"
cat "$tmp/mixer" >>"$tmp/qwen4-tuned.h"
mv "$tmp/qwen4-tuned.h" "$build/qwen4-tuned.h"
