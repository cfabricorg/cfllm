#!/bin/sh
# Two single-pixel input fixtures use the same decoder and question.
set -eu
model=${FLASH_V_GGUF:?set FLASH_V_GGUF to GLM-4.6V-Flash Q4_K_M}
projector=${FLASH_PROJECTOR:?set FLASH_PROJECTOR to its mmproj-F16.gguf}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
for color in red blue; do
    image="$dir/$color.ppm"
    {
        printf 'P6\n1 1\n255\n'
        if test "$color" = red; then printf '\377\000\000'; else printf '\000\000\377'; fi
    } >"$image"
    answer=$(./cfllm --cuda -q -c 256 -n 12 --image "$image" --mmproj "$projector" run "$model" \
        'What is the dominant color in this image? Answer with just one word.')
    echo "$answer" | grep -iw "$color"
done
# Exercise successful and rejected guesses at the post-image text positions.
python3 tools/bench-draft.py --require-draft -- --cuda --no-think -c 256 -n 40 \
    --image "$image" --mmproj "$projector" run "$model" \
    'List the integers from 1 to 50, separated by commas. No other words.'
if ./cfllm --cuda -c 128 -n 1 --image "$image" --mmproj "$projector" run "$model" 'Color?'; then
    echo 'Expected context rejection for image tokens' >&2
    exit 1
fi
echo 'GLM-4.6V image inputs passed'
