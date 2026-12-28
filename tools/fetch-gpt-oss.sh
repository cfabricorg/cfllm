#!/bin/sh
# Use the model layer, not the template or license layers.
set -eu
cd "$(dirname "$0")/.."
store=${OLLAMA_MODELS:-"$HOME/.ollama/models"}
manifest="$store/manifests/registry.ollama.ai/library/gpt-oss/20b"
dest=build/models/gpt-oss-20b.gguf

find_model() {
    [ -f "$manifest" ] || return 1
    digest=$(jq -er '.layers[] | select(.mediaType == "application/vnd.ollama.image.model")
        | .digest | select(test("^sha256:[0-9a-f]{64}$"))' "$manifest") || return 1
    blob="$store/blobs/sha256-${digest#sha256:}"
    [ -f "$blob" ] && [ "$(head -c 4 "$blob")" = GGUF ]
}

command -v jq >/dev/null || { echo "Install jq to read Ollama manifests" >&2; exit 1; }
if ! find_model; then
    ollama pull gpt-oss:20b
    find_model || { echo "Cannot locate GPT-OSS GGUF. Check OLLAMA_MODELS ($store)" >&2; exit 1; }
fi
mkdir -p build/models
if [ -L "$dest" ]; then
    unlink "$dest"
fi
ln -s "$(cd "$store" && pwd)/blobs/${blob##*/}" "$dest"
echo "$dest -> $blob"
