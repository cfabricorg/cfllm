#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
dest=build/models
mkdir -p "$dest"
base=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K
check_digest() {
    if command -v sha256sum >/dev/null; then sha256sum -c --status
    else shasum -a 256 -c --status
    fi
}
fetch() {
    path="$dest/$1"
    if printf '%s  %s\n' "$2" "$path" | check_digest 2>/dev/null; then return; fi
    tmp=$(mktemp "$dest/download.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl -fsSL --retry 2 --max-time 60 "$base/$1" -o "$tmp"
    printf '%s  %s\n' "$2" "$tmp" | check_digest
    mv "$tmp" "$path"
    trap - EXIT
}
if [ "${1:-}" = gguf ]; then
    base=https://huggingface.co/ggml-org/models/resolve/main/tinyllamas
    fetch stories260K.gguf 270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d
    exit
fi
fetch stories260K.bin b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696
fetch tok512.bin 037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312
