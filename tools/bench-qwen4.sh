#!/bin/sh
# Compare actual HTTP output rates. No routing, server restarts or cache manipulation.
set -eu
export LC_ALL=C
if [ "$#" -eq 0 ]; then set -- 8184; fi
dir=$(mktemp -d)
trap 'rm -r "$dir"' EXIT
printf 'port\tcase\tprompt_tokens\toutput_tokens\toutput_tok/s\ttext_vs_first_port\n'
for port do
    case "$port" in ''|*[!0-9]*) echo "Expected numeric loopback ports" >&2; exit 1 ;; esac
    while IFS='|' read -r name limit prompt; do
        body=$(jq -cn --arg prompt "$prompt" --argjson n "$limit" \
            '{model:"qwen4",prompt:$prompt,max_tokens:$n,temperature:0}')
        elapsed=$(curl --noproxy '*' -fsS --max-time 300 -w '%{time_total}' \
            -o "$dir/result" "http://127.0.0.1:$port/v1/completions" \
            -H 'Content-Type: application/json' -d "$body")
        n=$(jq -er '.usage.completion_tokens' "$dir/result")
        p=$(jq -er '.usage.prompt_tokens' "$dir/result")
        jq -ej '.choices[0].text' "$dir/result" >"$dir/text"
        if [ ! -e "$dir/$name" ]; then
            cp "$dir/text" "$dir/$name"
            same=baseline
        elif cmp -s "$dir/text" "$dir/$name"; then same=same
        else same=different
        fi
        awk -v t="$elapsed" -v n="$n" -v p="$p" -v port="$port" -v name="$name" -v same="$same" \
            'BEGIN {printf "%s\t%s\t%d\t%d\t%.2f\t%s\n",port,name,p,n,n/t,same}'
    done <<'CASES'
france|12|The capital of France is
repeat|12|The capital of France is
poem|48|Here is a short poem about the sea:
python|48|def fibonacci(n):
planet|48|The largest planet in our solar system is
python-repeat|48|def fibonacci(n):
CASES
done
