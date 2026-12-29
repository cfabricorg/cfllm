#!/bin/sh
# CPU startup must work without a usable NVIDIA driver, even for a CUDA
# profile overridden on the command line. An explicit GPU request must fail.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d build/device.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
: >"$tmp/libcuda.so.1"
export LD_LIBRARY_PATH="$PWD/$tmp"
export CUDA_VISIBLE_DEVICES=""
sed -e '/^\[local\]$/a\
device = "cuda"
' -e 's|\.\./build/models/|../models/|g' etc/stories.toml >"$tmp/cuda.toml"
./cfllm -q run etc/stories.toml hi >"$tmp/default"
./cfllm -q run build/models/stories260K.bin hi >"$tmp/bin"
cmp "$tmp/default" "$tmp/bin"
./cfllm --cpu -q run "$tmp/cuda.toml" hi >"$tmp/cpu"
cmp "$tmp/default" "$tmp/cpu"
if ./cfllm -q run "$tmp/cuda.toml" hi 2>"$tmp/error"; then exit 1; fi
grep -Eq 'NVIDIA driver|CUDA .*failed' "$tmp/error"
if ./cfllm --hybrid run etc/stories.toml hi 2>/dev/null; then exit 1; fi
if ./cfllm --cpu --cuda run etc/stories.toml hi 2>/dev/null; then exit 1; fi
sed 's/"cuda"/"hip"/' "$tmp/cuda.toml" >"$tmp/hip.toml"
export CFLLM_HIP_LIBRARY="$PWD/$tmp/missing.so"
./cfllm --auto -q run "$tmp/hip.toml" hi >"$tmp/auto" 2>"$tmp/error"
test ! -s "$tmp/error"
cmp "$tmp/default" "$tmp/auto"
./cfllm -q --cpu run etc/stories.toml --auto >"$tmp/literal"
./cfllm run --auto -q "$tmp/cuda.toml" --auto >"$tmp/auto"
cmp "$tmp/literal" "$tmp/auto"
./cfllm --cpu -q run "$tmp/hip.toml" hi >"$tmp/cpu"
cmp "$tmp/default" "$tmp/cpu"
if ./cfllm -q run "$tmp/hip.toml" hi 2>"$tmp/error"; then exit 1; fi
grep -q 'Cannot load HIP backend' "$tmp/error"
echo "CPU override and unavailable device checks passed"
