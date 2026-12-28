#!/bin/sh
# Native target only. Neither test sends a request to the gateway.
set -eu
cd "$(dirname "$0")/.."
port=$((30000 + $$ % 10000))
base="http://127.0.0.1:$port/v1"
request() { curl --noproxy '*' -fsS --max-time 180 "$@"; }

test "$(./cfllm -q -n 2 run etc/qwen4.toml 'The capital of France is')" = 'The capital of France is Paris.'
./cfllm -p "$port" etc/qwen4-exuo.toml &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for attempt in $(seq 1 300); do
    kill -0 "$pid"
    if request "$base/models" 2>/dev/null | grep -q '"id":"qwen4"'; then break; fi
    sleep 0.1
done
request "$base/models" | grep -q '"id":"qwen4"'
result=$(request "$base/completions" -d '{"model":"qwen4","prompt":"K","max_tokens":4}')
printf '%s\n' "$result" | grep -Fq '"text":"ubernetes 1."'
printf '%s\n' "$result" | grep -Fq '"completion_tokens":4'
code=$(curl --noproxy '*' -sS --max-time 5 -o /dev/null -w '%{http_code}' "$base/completions" \
    -d '{"model":"stories260K","prompt":"hello"}')
test "$code" = 400
events=$(request "$base/chat/completions" -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 2+2? Answer with one digit."}],"stream":true,"max_tokens":6}')
printf '%s\n' "$events" | grep -Fq '"content":"4"'
printf '%s\n' "$events" | grep -Fq 'data: [DONE]'
echo "Native Qwen4 CLI, completions, model isolation and streaming chat passed"
