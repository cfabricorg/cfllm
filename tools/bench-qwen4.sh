#!/bin/sh
# Compare actual HTTP output rates. No routing, server restarts or cache manipulation.
set -eu
export LC_ALL=C
case "${1-}" in
    --pairs) pairs=6 ;;
    --pairs=*)
        pairs=${1#--pairs=}
        case "$pairs" in ''|0*|*[!0-9]*) echo "Expected a positive pair count" >&2; exit 1 ;; esac
        [ "$pairs" -gt 0 ] 2>/dev/null || { echo "Pair count too large" >&2; exit 1; }
        ;;
    *) pairs=0 ;;
esac
if [ "$pairs" -gt 0 ]; then
    shift
    if { [ "$#" -ne 2 ] && [ "$#" -ne 4 ]; } || [ "$1" = "$2" ]; then
        echo "usage: $0 --pairs[=count] first-port second-port [max-tokens prompt]" >&2
        exit 1
    fi
    limit=${3-48}
    prompt=${4-'def fibonacci(n):'}
    case "$limit" in ''|0*|*[!0-9]*) echo "Expected a positive token limit" >&2; exit 1 ;; esac
    set -- "$1" "$2"
fi
if [ "$#" -eq 0 ]; then set -- 8184; fi
for port do
    case "$port" in ''|*[!0-9]*) echo "Expected numeric loopback ports" >&2; exit 1 ;; esac
done
dir=$(mktemp -d)
trap 'rm -r "$dir"' EXIT

request() {
    body=$(jq -cn --arg prompt "$3" --argjson n "$2" \
        '{model:"qwen4",prompt:$prompt,max_tokens:$n,temperature:0}')
    elapsed=$(curl --noproxy '*' -fsS --max-time 300 -w '%{time_total}' \
        -o "$dir/result" "http://127.0.0.1:$1/v1/completions" \
        -H 'Content-Type: application/json' -d "$body")
    n=$(jq -er '.usage.completion_tokens' "$dir/result")
    p=$(jq -er '.usage.prompt_tokens' "$dir/result")
    jq -ej '.choices[0].text' "$dir/result" >"$dir/$1.text"
}

if [ "$pairs" -gt 0 ]; then
    # Include warmup rounds in the output. Keep one request in flight.
    printf 'round\tport\tprompt_tokens\toutput_tokens\tseconds\toutput_tok/s\ttext_vs_other_port\n'
    i=0
    while [ "$i" -lt "$pairs" ]; do
        if [ $((i%2)) -eq 1 ]; then order="$2 $1"; else order="$1 $2"; fi
        for port in $order; do
            request "$port" "$limit" "$prompt"
            awk -v t="$elapsed" -v n="$n" -v p="$p" -v port="$port" -v i="$i" \
                'BEGIN {printf "%d\t%s\t%d\t%d\t%.6f\t%.2f",i,port,p,n,t,n/t}' > "$dir/$port.row"
        done
        if cmp -s "$dir/$1.text" "$dir/$2.text"; then same=same; else same=different; fi
        for port in $order; do printf '%s\t%s\n' "$(cat "$dir/$port.row")" "$same"; done
        i=$((i+1))
    done
    exit 0
fi

printf 'port\tcase\tprompt_tokens\toutput_tokens\toutput_tok/s\ttext_vs_first_port\n'
for port do
    while IFS='|' read -r name limit prompt; do
        request "$port" "$limit" "$prompt"
        if [ ! -e "$dir/$name" ]; then
            cp "$dir/$port.text" "$dir/$name"
            same=baseline
        elif cmp -s "$dir/$port.text" "$dir/$name"; then same=same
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
