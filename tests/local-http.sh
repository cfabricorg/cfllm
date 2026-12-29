#!/bin/sh
# Exercise the real offline model. This configuration has no upstream.
set -eu
cd "$(dirname "$0")/.."
port=$((20000 + $$ % 20000))
./cfllm "$@" -p "$port" etc/stories.toml &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
base="http://127.0.0.1:$port/v1"
request() { curl --noproxy '*' -fsS --max-time 5 "$@"; }
attempt=0
until request "$base/models" 2>/dev/null | grep -q '"stories260K"'; do
    kill -0 "$pid"
    attempt=$((attempt+1))
    test "$attempt" -lt 50
    sleep 0.1
done
request "$base/completions" -d '{"model":"stories260K","prompt":"Once upon a time","max_tokens":12}' |
    grep -Fq '"text":", there was a little girl named Lily. She"'
# Sequential connections should find the same worker's prompt cache.
# Hybrid Stories deliberately distributes requests across CPU and CUDA.
if [ "${1-}" != --hybrid ]; then
    request "$base/completions" -d '{"model":"stories260K","prompt":"Once upon a time","max_tokens":3}' |
        grep -Fq '"prompt_tokens_details":{"cached_tokens":4}'
fi
events=$(request "$base/chat/completions" -d '{"model":"stories260K","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":4,"stream":true}')
printf '%s\n' "$events" | grep -Fq '"content":" there"'
printf '%s\n' "$events" | grep -Fq 'data: [DONE]'
code=$(curl --noproxy '*' -sS --max-time 5 -o /dev/null -w '%{http_code}' "$base/completions" -d '{"model":"qwen4","prompt":"hello"}')
test "$code" = 400
echo "Local HTTP generation, streaming and model isolation passed"
sample() {
    request "$base/completions" -d "{\"model\":\"stories260K\",\"prompt\":\"Once upon a time\",\"max_tokens\":64,\"temperature\":0.9,\"top_k\":40,\"top_p\":0.95,\"seed\":$1}" |
        sed 's/^.*"text":"//;s/","finish_reason".*$//'
}
first=$(sample 42)
test -n "$first"
test "$first" = "$(sample 42)"
test "$first" != "$(sample 43)"
code=$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' "$base/completions" -d '{"model":"stories260K","prompt":"hi","top_p":1.1}')
test "$code" = 400
echo "Seeded sampling and invalid top_p checks passed"
if [ "$#" -gt 0 ]; then
    # Keep several workers busy. Compare text across streams and devices.
    jobs=""
    for i in 1 2 3 4 5 6 7 8; do
        (test "$(sample 42)" = "$first") &
        jobs="$jobs $!"
    done
    for job in $jobs; do wait "$job"; done
    echo "Concurrent $1 requests passed"
fi
