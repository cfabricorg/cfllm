#!/bin/sh
# A repeated tool template may reuse committed state, never the first user turn.
set -eu
cd "$(dirname "$0")/.."
port=$((31000+$$%8000))
dir=$(mktemp -d)
case "${2:---dflash}" in
    --dflash) method=DFlash2 ;;
    --mtp) method=MTP ;;
    *) exit 2 ;;
esac
./cfllm --cuda "${2:---dflash}" -p "$port" "${1:-etc/qwen4-exuo.toml}" 2>"$dir/server.log" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -rf "$dir"' EXIT
base=http://127.0.0.1:$port/v1
for attempt in $(seq 1 600); do
    kill -0 "$pid" || { cat "$dir/server.log"; exit 1; }
    if curl --noproxy '*' -fsS "$base/models" 2>/dev/null | grep -q qwen4; then break; fi
    sleep 0.1
done
chat() {
    jq -nc --arg fn "$1" --arg prompt "$2" '{
        model:"qwen4",temperature:0,max_tokens:8,
        tools:[{type:"function","function":{name:$fn,description:("Example tool. " * 24),
          parameters:{type:"object",properties:{}}}}],
        messages:[{role:"user",content:$prompt}]}' |
        curl --noproxy '*' -fsS --max-time 180 "$base/chat/completions" \
            -H 'Content-Type: application/json' --data-binary @- |
        jq -ce 'select(.usage.completion_tokens>0) | [.usage, .choices[0].message]'
}
chat lookup 'Say hello.' >"$dir/cold"
chat lookup 'What is two plus two?' >"$dir/other"
chat lookup 'Say hello.' >"$dir/warm"
cmp "$dir/cold" "$dir/warm"
chat search 'Say hello.' >"$dir/changed"
cat "$dir/server.log"
test "$(grep -c 'reused .* template tokens' "$dir/server.log")" = 2
test "$(grep -c "^$method blocks=" "$dir/server.log")" = 4
