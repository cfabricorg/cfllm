#!/bin/sh
# Native target only. Neither test sends a request to the gateway.
set -eu
cd "$(dirname "$0")/.."
port=$((30000 + $$ % 10000))
base="http://127.0.0.1:$port/v1"
request() { curl --noproxy '*' -fsS --max-time 180 "$@"; }

test "$(./cfllm --cpu --no-dflash --no-expert-mass -q -n 2 run etc/qwen4.toml 'The capital of France is')" = 'The capital of France is Paris.'
./cfllm --cpu --no-dflash --no-expert-mass -p "$port" etc/qwen4-exuo.toml &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for attempt in $(seq 1 300); do
    kill -0 "$pid"
    if request "$base/models" 2>/dev/null | grep -q '"id":"qwen4"'; then break; fi
    sleep 0.1
done
request "$base/models" | jq -e '.data[0] | .id=="qwen4" and .max_model_len==131072' >/dev/null
jq -nc '{model:"qwen4",messages:[{role:"user",content:("7"*131073)}]}' |
    curl --noproxy '*' -sS --max-time 10 "$base/chat/completions" --data-binary @- |
    jq -e '.error.code=="context_length_exceeded"' >/dev/null
result=$(request "$base/completions" -d '{"model":"qwen4","prompt":"K","max_tokens":4}')
printf '%s\n' "$result" | grep -Fq '"text":"ubernetes 1."'
printf '%s\n' "$result" | grep -Fq '"completion_tokens":4'
code=$(curl --noproxy '*' -sS --max-time 5 -o /dev/null -w '%{http_code}' "$base/completions" \
    -d '{"model":"stories260K","prompt":"hello"}')
test "$code" = 400
events=$(request "$base/chat/completions" -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 2+2? Answer with one digit."}],"stream":true,"max_tokens":6}')
printf '%s\n' "$events" | grep -Fq '"content":"4"'
printf '%s\n' "$events" | grep -Fq 'data: [DONE]'
history='{"model":"qwen4","messages":[{"role":"system","content":"Answer with a number."},{"role":"user","content":"Remember 73."},{"role":"assistant","content":"OK."},{"role":"user","content":"Which number?"}],"max_tokens":12,"stream":true,"stream_options":{"include_usage":true}}'
events=$(request "$base/chat/completions" -d "$history")
printf '%s\n' "$events" | grep -Fq '"choices":[],"usage":{"prompt_tokens":'
printf '%s\n' "$events" | sed -n 's/^data: \({.*}\)$/\1/p' |
    jq -es 'map(.choices[0].delta.content) | join("") | contains("73")' >/dev/null
result=$(request "$base/chat/completions" -d '{"model":"qwen4","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}],"tool_choice":"auto","messages":[{"role":"user","content":"Which number did lookup return?"},{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"lookup","arguments":"{}"}}]},{"role":"tool","tool_call_id":"a","content":"73"}],"max_tokens":16}')
printf '%s\n' "$result" | jq -e '.choices[0].message.content | contains("73")' >/dev/null
echo "Qwen4 CLI, model isolation, streaming, conversation history and tool results passed"
