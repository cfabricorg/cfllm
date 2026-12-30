#!/bin/sh
# Local Qwen4 HTTP parity, greedy verification, streaming and seeded sampling.
set -eu
cd "$(dirname "$0")/.."
device=${1:---cuda}
profile=${2:-etc/qwen4-exuo.toml}
case "${3:---dflash}" in
    --dflash) method=DFlash2; enabled=--dflash ;;
    --mtp) method=MTP; enabled=--mtp ;;
    *) exit 2 ;;
esac
dir=$(mktemp -d)
pid=
stop_server() {
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
trap 'stop_server; rm -rf "$dir"' EXIT
request() { curl --noproxy '*' -fsS --max-time 180 "$@"; }
port=$((31000+$$%8000))
limits="9 7 3 1"
blocks=2
if [ "$device" = --cuda ] && [ "$method" = DFlash2 ]; then
    # One prefill token, up to eight verified tokens, then a short final tile.
    limits="11 12 13 14 15 16 $limits"
    blocks=8
    if [ "$profile" = etc/qwen4-exuo.toml ]; then
        # A low acceptance opening followed by predictable C code.
        limits="48 $limits"
        blocks=$((blocks+1))
    fi
fi
for mode in target draft; do
    set -- -j 1 --no-dflash --no-mtp
    if [ "$device" = --cuda ]; then set -- "$@" --warmup; fi
    if [ "$mode" = draft ]; then
        set -- "$enabled"
        # Both shipped profiles should enable DFlash2 on their own.
        case "$method/$profile" in
            DFlash2/etc/qwen4.toml|DFlash2/etc/qwen4-exuo.toml) set -- ;;
        esac
        set -- "$@" --no-warmup
    fi
    port=$((port+1))
    base=http://127.0.0.1:$port/v1
    ./cfllm "$device" "$@" -p "$port" "$profile" 2>"$dir/$mode.log" &
    pid=$!
    for attempt in $(seq 1 600); do
        kill -0 "$pid" || { cat "$dir/$mode.log"; exit 1; }
        if request "$base/models" 2>/dev/null | grep -q qwen4; then break; fi
        sleep 0.1
    done
    if [ "$device" = --cuda ]; then
        # Race cold expert lookups on four decoders and compare with
        # one serial decoder that prepared its expert views at startup.
        jobs=
        i=0
        for prompt in 'def gcd(a, b):' 'The largest planet is' 'Once upon a time' 'int main() {'; do
            i=$((i+1))
            request "$base/completions" -H 'Content-Type: application/json' \
                -d "{\"model\":\"qwen4\",\"prompt\":\"$prompt\",\"temperature\":0,\"max_tokens\":16}" >"$dir/$mode.job$i" &
            jobs="$jobs $!"
        done
        for job in $jobs; do wait "$job"; done
        for i in 1 2 3 4; do
            jq -e '.choices[0].text | select(length>0)' "$dir/$mode.job$i" >"$dir/$mode.text$i"
            if [ "$mode" = draft ]; then cmp "$dir/target.text$i" "$dir/draft.text$i"; fi
        done
    fi
    for limit in $limits; do
        prompt='def fibonacci(n):'
        if [ "$limit" = 48 ]; then prompt='int main(int argc, char **argv) {'; fi
        stream=false
        temperature=0
        if [ "$limit" = 7 ]; then stream=true; fi
        if [ "$limit" = 3 ]; then temperature=0.65; fi
        # The three-token request bypasses CUDA DFlash2. The longer
        # sampled stream must verify proposals and preserve the seed.
        if [ "$limit" = 13 ]; then temperature=0.65; stream=true; fi
        request "$base/completions" -H 'Content-Type: application/json' \
            -d "{\"model\":\"qwen4\",\"prompt\":\"$prompt\",\"seed\":12,\"top_k\":10,\"temperature\":$temperature,\"stream\":$stream,\"max_tokens\":$limit}" >"$dir/body"
        if [ "$stream" = true ]; then
            grep -Fq 'data: [DONE]' "$dir/body"
            sed -n 's/^data: \({.*}\)$/\1/p' "$dir/body" |
                jq -es 'map(.choices[0].text) | join("") | select(length>0)' >"$dir/$mode.$limit"
        else
            jq -e --argjson n "$limit" 'select(.usage.completion_tokens==$n) | .choices[0].text' \
                "$dir/body" >"$dir/$mode.$limit"
        fi
        if [ "$mode" = draft ]; then cmp "$dir/target.$limit" "$dir/draft.$limit"; fi
    done
    stop_server
done
if [ "$device" = --cuda ]; then blocks=$((blocks+4)); fi
if grep -Eq '^(MTP|DFlash2) blocks=' "$dir/target.log"; then exit 1; fi
test "$(grep -c "^$method blocks=" "$dir/draft.log")" = "$blocks"
echo "$method HTTP, SSE, seeded sampling and single-token limit passed"
