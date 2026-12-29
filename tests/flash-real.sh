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
# Cross several lookup windows and a short tail. Check the completion
# against ordinary greedy steps with exactly the same context budget.
prompt='List the integers from 1 to 50, separated by commas. No other words.'
serial=$(CFLLM_FLASH_NO_DRAFT=1 ./cfllm --cuda -q --no-think -c 64 -n 40 run "$file" "$prompt")
lookup=$(CFLLM_FLASH_NO_DRAFT=0 ./cfllm --cuda -q --no-think -c 64 -n 40 run "$file" "$prompt")
test -n "$serial"
test "$serial" = "$lookup"
if CUDA_VISIBLE_DEVICES="" ./cfllm --cuda -n 1 run "$file" test; then
    echo "Expected --cuda to fail with no device" >&2
    exit 1
fi
echo 'GLM Flash CPU and CUDA continuations passed'
