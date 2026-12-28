#!/bin/sh
# Use a complete GLM-4.7-Flash GGUF. Both backends must stop on their own.
set -eu
file=${FLASH_GGUF:?set FLASH_GGUF to a GLM-4.7-Flash GGUF}
./cfllm inspect "$file" | grep -q 'family=GLM-4.7-Flash'
for mode in --cpu --cuda; do
    result=$(./cfllm "$mode" -q --no-think -c 64 -n 8 run "$file" 'What is 2+2? Answer with one digit.')
    test "$result" = 4
    result=$(./cfllm "$mode" -q -c 64 -n 32 run "$file" 'Count from 1 to 5 using commas.')
    test "$result" = '1, 2, 3, 4, 5'
done
if CUDA_VISIBLE_DEVICES="" ./cfllm --cuda -n 1 run "$file" test; then
    echo "Expected --cuda to fail with no device" >&2
    exit 1
fi
echo 'GLM Flash CPU and CUDA continuations passed'
