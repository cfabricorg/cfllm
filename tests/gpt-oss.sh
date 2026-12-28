#!/bin/sh
# Native Metal, no Ollama service needed.
set -eu
cd "$(dirname "$0")/.."
./cfllm inspect etc/gptoss.toml | grep -q "MXFP4 tensors=72"
port=$((20000 + $$ % 20000))
base=http://127.0.0.1:$port/v1
./cfllm -q -p "$port" etc/gptoss.toml &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
request() {
    curl --noproxy '*' -fsS --max-time 150 "$@"
}
for i in 1 2 3 4 5 6 7 8 9 10; do
    kill -0 "$pid"
    if request "http://127.0.0.1:$port/health" 2>/dev/null; then break; fi
    sleep 1
done
request "$base/models" | jq -e '.data[0] | .id == "gpt-oss:20b" and .owned_by == "cfllm" and .max_model_len == 131072' >/dev/null
body='{"model":"gpt-oss:20b","messages":[{"role":"user","content":"Reply with the number 7."}],"reasoning_effort":"medium","max_tokens":256}'
request "$base/chat/completions" -d "$body" | jq -e '.choices[0].message.content == "7" and .usage.completion_tokens > 0' >/dev/null
events=$(request "$base/chat/completions" -d "$(echo "$body" | jq -c '.stream=true | .stream_options={include_usage:true}')")
printf '%s\n' "$events" | grep -Fq 'data: [DONE]'
printf '%s\n' "$events" | sed -n 's/^data: \({.*}\)$/\1/p' | jq -se '
    ([.[].choices[].delta.content // empty] | join("")) == "7" and
    (last.usage | .prompt_tokens > 0 and .prompt_tokens_details.cached_tokens == .prompt_tokens)' >/dev/null
direct=$(echo "$body" | jq -c '.reasoning_effort="none" | .max_tokens=8')
request "$base/chat/completions" -d "$direct" | jq -e '
    .choices[0].message.content == "7" and .choices[0].finish_reason == "stop" and
    .usage.prompt_tokens_details.cached_tokens == 1' >/dev/null
echo 'GPT-OSS model discovery, chat, cached prompt and streaming passed'
