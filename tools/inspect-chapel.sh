#!/bin/sh
# Inspect standalone Chapel exports and the actual linked macOS code.
set -eu
cf=$1
build=$2
out=$build/asm/after
mkdir -p "$out"
for file in src/kernels/*.chpl src/models/*.chpl src/train/*.chpl; do
    grep -q '^export proc ' "$file" || continue
    name=$(basename "$file" .chpl)
    "$cf" -c "$file" -o "$out/$name.o"
    otool -tvV "$out/$name.o" > "$out/$name.s"
done
otool -tvV cfllm > "$out/cfllm.s"
otool -tvV "$build/gptoss.dylib" > "$out/gptoss.dylib.s"
cp "$build/qscore.ptx" "$out/"
# Match the library assembled by gpt_library, including its inline helpers.
{
    printf '#define CFABRIC_MLX 1\n'
    cat "$build/gpt-linear.metal"
    for name in head vocab batch bias residual; do
        printf '\n#define cf_mlx_0 cf_%s\n' "$name"
        cat "$build/gpt-$name.metal"
        printf '\n#undef cf_mlx_0\n'
    done
    cat src/kernels/gptoss.metal
} > "$out/gptoss.metal"
if [ -z "${METAL:-}" ]; then
    METAL=$(xcrun --find metal)
    # Some Xcode installations resolve a stub despite a mounted toolchain.
    if ! "$METAL" --version >/dev/null 2>&1; then
        for compiler in /var/run/com.apple.security.cryptexd/mnt/*/Metal.xctoolchain/usr/bin/metal; do
            if [ -x "$compiler" ]; then METAL=$compiler; fi
        done
    fi
fi
for file in "$build/gpt-linear.metal" "$build/gpt-head.metal" "$build/gpt-vocab.metal" "$build/gpt-batch.metal" "$build/gpt-bias.metal" "$build/gpt-residual.metal" "$build/qscore.metal" "$out/gptoss.metal"; do
    "$METAL" -fmodules-cache-path="$PWD/$out/cache" -S -emit-llvm \
        -o "$out/$(basename "$file").ll" "$file"
done
echo "ARM64, PTX and Metal AIR written to $out"
