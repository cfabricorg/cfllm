#!/bin/sh
# Rotate three configurations in the same binary. Use the CLI's inference
# timer so process startup, checkpoint loading and weight packing stay out.
set -eu
export LC_ALL=C
exe=${1:-build/cfllm-tuned}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'round\tmode\tdecode_tok/s\toutput_tok/s\ttext_vs_default\n'
round=0
for order in 'default tuned route' 'tuned route default' 'route default tuned'; do
    round=$((round+1))
    for mode in $order; do
        unset CFLLM_DISABLE_TILE_PROFILE CFLLM_CUDA_ROUTE
        profile=matched
        case "$mode" in
            default) export CFLLM_DISABLE_TILE_PROFILE=1; profile=inactive ;;
            route) export CFLLM_CUDA_ROUTE=1 ;;
        esac
        if ! "$exe" --cuda --dflash --no-expert-mass -c 1024 -n 48 run \
            etc/qwen4-exuo.toml 'def fibonacci(n):' >"$tmp/$mode" 2>"$tmp/$mode.log" ||
           ! grep -Fxq "Qwen4 packed projection profile $profile" "$tmp/$mode.log"; then
            cat "$tmp/$mode.log" >&2
            exit 1
        fi
    done
    grep -q '^Qwen4 CUDA routing enabled' "$tmp/route.log" ||
        { cat "$tmp/route.log" >&2; exit 1; }
    for mode in $order; do
        same=same
        if ! cmp -s "$tmp/default" "$tmp/$mode"; then same=different; fi
        awk -v mode="$mode" -v round="$round" -v same="$same" '
            /^prompt \(CUDA\):/ && $7=="decode" && $10=="output" && $13=="(48)" {
                printf "%d\t%s\t%s\t%s\t%s\n",round,mode,$8,$11,same
                found=1
            }
            END { if (!found) exit 1 }' "$tmp/$mode.log" ||
            { cat "$tmp/$mode.log" >&2; exit 1; }
    done
    cmp "$tmp/default" "$tmp/tuned"
done
