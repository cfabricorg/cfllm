#!/bin/sh
# Exercise the real offline model. This configuration has no upstream.
set -eu
cd "$(dirname "$0")/.."
port=$((20000 + $$ % 20000))
cfg=$(mktemp ./test-local.XXXXXX)
sed "s/^port = .*/port = $port/" stories.toml > "$cfg"
./cfllm "$cfg" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -f "$cfg"' EXIT
base="http://127.0.0.1:$port/v1"
request() { curl --noproxy '*' -fsS --max-time 5 "$@"; }
for attempt in 1 2 3 4 5; do
    if request "$base/models" 2>/dev/null | grep -q '"stories260K"'; then break; fi
    sleep 0.1
done
kill -0 "$pid"
request "$base/completions" -d '{"model":"stories260K","prompt":"Once upon a time","max_tokens":12}' |
    grep -Fq '"text":", there was a little girl named Lily. She"'
events=$(request "$base/chat/completions" -d '{"model":"stories260K","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":4,"stream":true}')
printf '%s\n' "$events" | grep -Fq '"content":" there"'
printf '%s\n' "$events" | grep -Fq 'data: [DONE]'
code=$(curl --noproxy '*' -sS --max-time 5 -o /dev/null -w '%{http_code}' "$base/completions" -d '{"model":"qwen4","prompt":"hello"}')
test "$code" = 400
echo "Local HTTP generation, streaming and model isolation passed"
