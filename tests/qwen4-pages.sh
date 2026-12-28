#!/bin/sh
# Linux CUDA integration test for the shipped Exuo snapshot, before any prompt.
set -eu
cd "$(dirname "$0")/.."
port=$((41000+$$%8000))
./cfllm --cuda --dflash -p "$port" etc/qwen4-exuo.toml &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for attempt in $(seq 1 600); do
    kill -0 "$pid"
    if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" 2>/dev/null | grep -q qwen4; then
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
