#!/bin/sh
# Linux CUDA integration test for the shipped snapshots, before any prompt.
set -eu
cd "$(dirname "$0")/.."
check_pages() (
    set -eu
    port=$1
    ./cfllm --cuda "$2" -p "$port" "$3" &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
    for attempt in $(seq 1 600); do
        kill -0 "$pid"
        if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" 2>/dev/null | grep -q qwen4; then
            if [ "$2" = --mtp ]; then
                # The dense vocabulary head is ~970 MiB. Warming even the
                # smaller expert bank would add 512 MiB before routing.
                awk '/^RssFile:/ { print $0; rss=$2 } END { exit !(rss>950000 && rss<1400000) }' "/proc/$pid/status"
                exit 0
            fi
            # The 128 n-gram shards occupy ~19 GiB. Input embeddings and
            # the two draft codebooks add ~697 MiB. Allow boundary faults.
            awk '
                /^[0-9a-f]+-/ { weight=($0 ~ /\.safetensors$/) }
                /^Size:/ { size=$2 }
                /^Rss:/ { rss=$2 }
                /^VmFlags:/ && weight {
                    if (/ rr /) { sparse+=size; touched+=rss }
                    else dense+=rss
                }
                END {
                    print "KiB sparse", sparse, "sparse RSS", touched, "dense RSS", dense
                    exit !(sparse>20680000 && touched<32768 && dense>800000)
                }
            ' "/proc/$pid/smaps"
            exit 0
        fi
        sleep 0.1
    done
    exit 1
)
port=$((41000+$$%8000))
check_pages "$port" --dflash etc/qwen4-exuo.toml
check_pages "$((port+1))" --mtp etc/qwen4.toml
