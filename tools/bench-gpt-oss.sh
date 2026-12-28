#!/bin/sh
# Measure full chat requests including prefill and reasoning, after one warm-up.
set -eu
only=0
effort=low
label=candidate
if [ "${1:-}" = --only ] || [ "${1:-}" = --direct ]; then
    if [ "$1" = --direct ]; then effort=none; label=direct; fi
    only=1
    shift
    [ -n "${1:-}" ] || { echo "Missing port" >&2; exit 1; }
fi
candidate=${1:-}
case "$candidate" in *[!0-9]*) echo "Usage: $0 [[--only|--direct] candidate-port]" >&2; exit 1;; esac
request() {
    curl --noproxy '*' -fsS --max-time 180 -H 'Content-Type: application/json' \
        -d "$body" -w '\n%{time_total}\n' "http://127.0.0.1:$1/v1/chat/completions"
}
measure() {
    result=$(request "$1")
    elapsed=$(printf '%s\n' "$result" | tail -1)
    response=$(printf '%s\n' "$result" | sed '$d')
    answer=$(printf '%s\n' "$response" | jq -er '.choices[0].message.content | select(length>0)')
    tokens=$(printf '%s\n' "$response" | jq -er '.usage |
        if (.completion_tokens_details.cached_tokens // 0) > 0
        then error("Completion replay invalidates the benchmark")
        else .completion_tokens | select(.>0) end')
    rate=$(awk -v n="$tokens" -v t="$elapsed" 'BEGIN {printf "%.2f",n/t}')
    echo "$2,$i,$tokens,$elapsed,$rate"
}
echo 'server,trial,completion_tokens,seconds,end_to_end_tok_s'
for i in 0 1 2 3; do
    body=$(jq -nc --arg n "$i" --arg effort "$effort" '{model:"gpt-oss:20b",temperature:0,reasoning_effort:$effort,
        max_tokens:512,messages:[{role:"user",content:("Starting at "+$n+", list 40 consecutive integers separated by commas. Output only the numbers.")}]}')
    if [ "$i" = 0 ]; then
        if [ "$only" = 0 ]; then request 11434 >/dev/null; fi
        if [ -n "$candidate" ]; then request "$candidate" >/dev/null; fi
        continue
    fi
    if [ "$only" = 1 ]; then
        measure "$candidate" "$label"
        expected=$(jq -nr --argjson n "$i" '[range($n;$n+40)]|join(",")')
        actual=$(printf '%s' "$answer" | tr -d '[:space:]')
        if [ "$actual" != "$expected" ]; then
            echo "Incorrect sequence in trial $i" >&2
            exit 1
        fi
        continue
    fi
    measure 11434 ollama
    if [ -n "$candidate" ]; then
        reference=$answer
        measure "$candidate" candidate
        if [ "$reference" != "$answer" ]; then
            echo "Trial $i differs from Ollama" >&2
            exit 1
        fi
    fi
done
