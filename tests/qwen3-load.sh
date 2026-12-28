#!/bin/sh
set -eu
dir=$(cd "${1:?pass the local Qwen3-8B directory}" && pwd)
tmp=$(mktemp -d build/q3-load.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
PATH="" ./cfllm inspect qwen3 "$dir" >"$tmp/report"
grep -q '"layers":36,"tensors":1227,' "$tmp/report"
for path in "$dir"/*.safetensors; do ln -s "$path" "$tmp/"; done
index=model.safetensors.index.json
reject() {
    if ./cfllm inspect qwen3 "$tmp" >"$tmp/out" 2>"$tmp/error"; then exit 1; fi
    test ! -s "$tmp/out"
}
cp "$dir/$index" "$tmp/$index"
for change in 's/"num_key_value_heads": 8/"num_key_value_heads": 32/' \
              's/"hidden_act": "silu"/"hidden_act": "relu"/' \
              's/"full_attention"/"sliding_attention"/'; do
    sed "$change" "$dir/config.json" >"$tmp/config.json"
    reject
done
cp "$dir/config.json" "$tmp/config.json"
sed 's/model.layers.35.self_attn.k_norm.weight/missing.scale/' "$dir/$index" >"$tmp/$index"
reject
grep -q 'model.layers.35.self_attn.k_norm.weight' "$tmp/error"
sed 's/model-00002-of-00002/model-00001-of-00002/g' "$dir/$index" >"$tmp/$index"
reject
echo "Qwen3 configuration, shard assignments and late-layer validation passed"
