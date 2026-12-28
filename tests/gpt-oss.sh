#!/bin/sh
# Native Metal, no Ollama service needed.
set -eu
cd "$(dirname "$0")/.."
./cfllm inspect etc/gptoss.toml | grep -q "MXFP4 tensors=72"
port=$((20000 + $$ % 20000))
base=http://127.0.0.1:$port/v1
CFLLM_METAL_BENCH=1 ./cfllm --metal --warmup -q -p "$port" etc/gptoss.toml &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
request() {
    curl --noproxy '*' -fsS --max-time 150 "$@"
}
for i in $(seq 1 120); do
    kill -0 "$pid"
    if request "http://127.0.0.1:$port/health" 2>/dev/null; then break; fi
    sleep 1
done
request "$base/models" | jq -e '.data[0] | .id == "gpt-oss:20b" and .owned_by == "cfllm" and .max_model_len == 131072' >/dev/null
# An ordinary process starting second must also respect the reservation.
if failure=$(env -u CFLLM_METAL_BENCH ./cfllm --metal -n 1 run etc/gptoss.toml hi 2>&1); then
    echo "Expected the active Metal benchmark to prevent a second mapping" >&2
    exit 1
fi
printf '%s\n' "$failure" | grep -Fq 'A CFLLM Metal benchmark is running'
body='{"model":"gpt-oss:20b","messages":[{"role":"user","content":"Reply with the number 7."}],"reasoning_effort":"medium","max_tokens":256}'
request "$base/chat/completions" -d "$body" | jq -e '
    .choices[0].message.content == "7" and .usage.completion_tokens > 0 and
    .timings.prompt_n == .usage.prompt_tokens and
    .timings.predicted_n == .usage.completion_tokens-1 and
    .usage.completion_tokens_details.reasoning_tokens >= 0 and
    .usage.completion_tokens_details.reasoning_tokens < .usage.completion_tokens and
    .usage.prompt_tokens_details.cached_tokens == 0 and
    .usage.completion_tokens_details.cached_tokens == 0' >/dev/null
events=$(request "$base/chat/completions" -d "$(echo "$body" | jq -c '.stream=true | .stream_options={include_usage:true}')")
printf '%s\n' "$events" | grep -Fq 'data: [DONE]'
printf '%s\n' "$events" | sed -n 's/^data: \({.*}\)$/\1/p' | jq -se '
    ([.[].choices[].delta.content // empty] | join("")) == "7" and
    (last.timings | .prompt_n == 0 and .predicted_n == 0 and .predicted_per_second == 0) and
    (last.usage | .prompt_tokens > 0 and .prompt_tokens_details.cached_tokens == .prompt_tokens and
        .completion_tokens_details.cached_tokens == .completion_tokens)' >/dev/null
# An omitted budget uses the reasoning default. An explicit cap still
# takes precedence, including when replaying a longer completion.
request "$base/chat/completions" -d "$(echo "$body" | jq -c 'del(.max_tokens)')" | jq -e '
    .choices[0].message.content == "7" and .choices[0].finish_reason == "stop"' >/dev/null
request "$base/chat/completions" -d "$(echo "$body" | jq -c '.max_completion_tokens=1')" | jq -e '
    .choices[0].finish_reason == "length" and .usage.completion_tokens == 1' >/dev/null
for bad in 0 null; do
    status=$(curl --noproxy '*' -sS --max-time 10 -o /dev/null -w '%{http_code}' \
        "$base/chat/completions" -d "$(echo "$body" | jq -c --argjson n "$bad" '.max_tokens=$n')")
    test "$status" = 400
done
direct=$(echo "$body" | jq -c '.reasoning_effort="none" | .max_tokens=8')
request "$base/chat/completions" -d "$direct" | jq -e '
    .choices[0].message.content == "7" and .choices[0].finish_reason == "stop" and
    .usage.completion_tokens_details.reasoning_tokens == 0 and
    .usage.prompt_tokens_details.cached_tokens == 1' >/dev/null
# Replaying a shorter budget must preserve a resumable longer prefix.
resume=$(echo "$direct" | jq -c '.messages[0].content="List the first ten positive integers separated by commas."')
for count in 4 2 32; do
    value=$(request "$base/chat/completions" -d "$(echo "$resume" | jq -c --argjson n "$count" '.max_tokens=$n')")
    case $count in
        4) prefix=$(echo "$value" | jq -er '.choices[0].message.content | select(length>0)')
           echo "$value" | jq -e '.usage.completion_tokens_details.cached_tokens == 0' >/dev/null ;;
        2) echo "$value" | jq -e '.usage.completion_tokens_details.cached_tokens == 2' >/dev/null ;;
        32) echo "$value" | jq -e --arg p "$prefix" '
            .usage.completion_tokens_details.cached_tokens == 4 and
            .timings.predicted_n == .usage.completion_tokens-4 and
            (.choices[0].message.content | startswith($p) and length>($p|length))' >/dev/null ;;
    esac
done
# A changed question can reuse a developer message longer than the local ring.
shared=$(echo "$direct" | jq -c '.max_tokens=1 |
    .messages=[{"role":"developer","content":("context " * 150)}, .messages[0]]')
request "$base/chat/completions" -d "$shared" | jq -e '.usage.prompt_tokens > 128' >/dev/null
changed=$(echo "$shared" | jq -c '.messages[1].content="Give the number 9."')
request "$base/chat/completions" -d "$changed" | jq -e '
    .usage | .prompt_tokens_details.cached_tokens > 128 and
    .prompt_tokens_details.cached_tokens < .prompt_tokens and
    .completion_tokens_details.cached_tokens == 0' >/dev/null
echo 'GPT-OSS model discovery, chat, cached prompt and streaming passed'
