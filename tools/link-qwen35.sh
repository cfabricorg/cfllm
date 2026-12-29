#!/bin/sh
# Link an installed model without starting Ollama or downloading weights.
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
    tev1) tag=tev1/latest ;;
    ornith) tag=ornith/9b ;;
    *) echo "usage: $0 tev1|ornith" >&2; exit 1 ;;
esac
store=$(cd "${OLLAMA_MODELS:-$HOME/.ollama/models}" && pwd)
manifest=$store/manifests/registry.ollama.ai/library/$tag
digest=$(jq -er '.layers[] | select(.mediaType == "application/vnd.ollama.image.model")
    | .digest | select(test("^sha256:[0-9a-f]{64}$"))' "$manifest")
blob=$store/blobs/sha256-${digest#sha256:}
[ "$(head -c 4 "$blob")" = GGUF ] || { echo "Missing GGUF for $tag" >&2; exit 1; }
mkdir -p build/models
dest=build/models/$1.gguf
if [ -L "$dest" ]; then
    [ "$(readlink "$dest")" = "$blob" ] && exit 0
    ln -sfn "$blob" "$dest"
else
    ln -s "$blob" "$dest"
fi
echo "$dest -> $blob"
