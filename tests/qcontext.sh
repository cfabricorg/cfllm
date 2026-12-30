#!/bin/sh
# Use a missing target to observe parsed settings without opening any weights.
set -eu
cd "$(dirname "$0")/.."
profile=$(mktemp build/context.XXXXXX)
trap 'unlink "$profile"' EXIT
help=$(./cfllm help options)
for option in -j --cpu --cuda --hip --metal --hybrid --context --mtp --no-mtp --dflash --no-dflash --vocab --draft-vocab --expert-mass --no-expert-mass --tensor-cores --no-tensor-cores; do
    printf '%s\n' "$help" | grep -q -- "$option"
done
write_profile() {
    printf '%s\n' '[snapshot]' 'target = "missing-target"' 'draft = "missing-draft"' \
        'tokenizer = "missing-tokenizer"' 'token = 42' "$1" >"$profile"
}
expect() {
    want=$1
    shift
    log=$(./cfllm "$@" "$profile" 2>&1 || :)
    printf '%s\n' "$log" | grep -Fxq "Qwen4 context: $want tokens"
}
reject() {
    if ./cfllm "$@" "$profile" 2>&1 | grep -q '^Qwen4 context:'; then exit 1; fi
}
write_profile ''
expect 131072
expect 131072 --vocab 32768
reject --vocab 0
reject --vocab 1x
reject --vocab -1
reject --vocab 32768 --vocab 65536
./cfllm --vocab 32768 inspect "$profile" 2>&1 | grep -q 'requires local generation'
./cfllm --vocab 32768 etc/cfllm.toml 2>&1 | grep -q 'requires local generation'
write_profile 'device = "hip"'
expect 131072
expect 131072 --cpu
reject --hip --cuda
reject --hip --tensor-cores
./cfllm --hip --cuda run etc/gguf.toml hi 2>&1 | grep -q 'device'
write_profile 'device = "metal"'
expect 131072 --hip
expect 131072
expect 131072 --cpu
reject --metal --cuda
write_profile 'device = "cuda"
tensor_cores = true'
expect 131072
printf '%s\n' "$log" | grep -q '^Qwen4 Tensor Cores:'
expect 131072 --no-tensor-cores
if printf '%s\n' "$log" | grep -q '^Qwen4 Tensor Cores:'; then exit 1; fi
expect 131072 --cpu
if printf '%s\n' "$log" | grep -q '^Qwen4 Tensor Cores:'; then exit 1; fi
reject --tensor-cores --cpu
reject --tensor-cores --no-tensor-cores
write_profile 'tensor_cores = false'
expect 131072 --cuda --tensor-cores
printf '%s\n' "$log" | grep -q '^Qwen4 Tensor Cores:'
reject --tensor-cores
write_profile 'tensor_cores = 1'
reject
write_profile 'cuda_blocking = true'
expect 131072 --metal
expect 131072
write_profile 'cuda_blocking = "auto"'
expect 131072
write_profile 'cuda_blocking = "always"'
reject
write_profile 'cuda_blocking = 1'
reject
write_profile 'dflash = true'
expect 131072 --no-dflash
expect 131072 --draft-vocab 65536
reject --draft-vocab 4095
reject --draft-vocab 1x
reject --draft-vocab 65536 --draft-vocab 8192
reject --draft-vocab 65536 --no-dflash
reject --draft-vocab 65536 --mtp
write_profile 'draft_vocab = 65536'
expect 131072 --dflash --draft-vocab 8192
expect 131072 --no-dflash
write_profile 'draft_vocab = 4095'
reject
write_profile 'draft_vocab = "65536"'
reject
write_profile 'dflash = false'
expect 131072 --dflash
reject --dflash --no-dflash
write_profile 'dflash = "true"'
reject
write_profile 'dflash = 1'
reject
write_profile 'mtp = true'
expect 131072 --no-mtp
expect 131072 --dflash
reject --mtp --no-mtp
reject --mtp --dflash
write_profile 'dflash = true'
expect 131072 --mtp
write_profile 'mtp = "true"'
reject
write_profile 'mtp = true
dflash = true'
reject
write_profile 'context = 4096'
expect 4096
expect 4096 --expert-mass 50
expect 4096 --expert-mass 99
reject --expert-mass 49
reject --expert-mass 100
reject --expert-mass 8x
reject --expert-mass 82 --expert-mass 82
reject --expert-mass 82 --no-expert-mass
reject --no-expert-mass --expert-mass 82
reject --no-expert-mass --no-expert-mass
expect 65536 -c 65536
expect 1048576 --context 1048576
expect 131072 -c 128k
expect 1048576 --context 1024K
reject -c 1025k
reject -c 9999999K
reject -c 0k
reject -c k
reject --context 1kk
reject --context 1048577
reject -c 0
reject -c 2 --context 3
reject --context 1foo
write_profile 'context = 1048577'
reject
write_profile 'context = 0'
reject
write_profile 'context = "4096"'
reject
write_profile 'expert_mass = 82'
expect 131072
printf '%s\n' "$log" | grep -q 'retains at least 82%'
expect 131072 --expert-mass 95
printf '%s\n' "$log" | grep -q 'retains at least 95%'
expect 131072 --no-expert-mass
if printf '%s\n' "$log" | grep -q 'Adaptive Qwen4 routing'; then exit 1; fi
for mass in 50 99; do
    write_profile "expert_mass = $mass"
    expect 131072
done
for mass in 0 49 100 82.5 true '"82"'; do
    write_profile "expert_mass = $mass"
    reject
done
# Exercise the shipped settings without needing the checkpoints or a GPU.
for shipped in etc/qwen4.toml etc/qwen4-exuo.toml; do
    sed 's|^target = .*|target = "missing-target"|' "$shipped" >"$profile"
    expect 131072
    printf '%s\n' "$log" | grep -q 'retains at least 82%'
    if [ "$shipped" = etc/qwen4-exuo.toml ]; then
        printf '%s\n' "$log" | grep -q 'Qwen4 Tensor Cores'
        expect 131072 --no-tensor-cores
    fi
    if printf '%s\n' "$log" | grep -q 'Qwen4 Tensor Cores'; then exit 1; fi
    # A CLI draft budget is only accepted when DFlash2 is active.
    expect 131072 --draft-vocab 8192
    expect 131072 --cpu --no-dflash --no-expert-mass
    if printf '%s\n' "$log" | grep -q 'Adaptive Qwen4 routing'; then exit 1; fi
done
echo "Qwen4 profile defaults, CLI precedence and bounds passed"
