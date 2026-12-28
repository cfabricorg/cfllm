#!/bin/sh
# Exercise the real listener without requiring a checkpoint or an upstream.
set -eu
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
pid=
stop() {
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
trap 'stop; rm -rf "$dir"' EXIT
port=$((21000+$$%8000))
profile=$dir/server.toml
check() {
    n=$1
    shift
    ./cfllm -p "$port" "$@" "$profile" >"$dir/out" 2>&1 &
    pid=$!
    for attempt in $(seq 1 50); do
        kill -0 "$pid" || { cat "$dir/out"; exit 1; }
        if grep -Fq "($n workers)" "$dir/out"; then stop; return; fi
        sleep 0.1
    done
    cat "$dir/out"
    exit 1
}
reject() {
    # Never leave a listener running if a bad option is accepted.
    ./cfllm -p "$port" "$@" >"$dir/out" 2>&1 &
    pid=$!
    for attempt in $(seq 1 50); do
        if ! kill -0 "$pid" 2>/dev/null; then
            if wait "$pid"; then exit 1; fi
            pid=
            return
        fi
        sleep 0.05
    done
    exit 1
}
sed '/^workers =/d' etc/cfllm.toml >"$profile"
check 4
check 1 -j 1
sed 's/^workers = .*/workers = 2/' etc/cfllm.toml >"$profile"
check 2
check 3 -j 3
check 64 -j 64
for n in 0 65 -1 1x; do reject -j "$n" "$profile"; done
reject -j 1 -j 2 "$profile"
reject "$profile" -j
for n in 0 65 '"4"' true; do
    sed "s/^workers = .*/workers = $n/" etc/cfllm.toml >"$profile"
    reject "$profile"
done
sed 's/^workers = .*/warmup = "true"/' etc/cfllm.toml >"$profile"
reject "$profile" --no-warmup
sed 's/^workers = .*/warmup = true/' etc/cfllm.toml >"$profile"
# A proxy can only start when warmup is disabled.
reject "$profile"
check 4 --no-warmup
reject "$profile" --warmup --no-warmup
sed 's/^workers = .*/warmup = false/' etc/cfllm.toml >"$profile"
check 4
reject "$profile" --warmup
echo "Server worker and warmup defaults, TOML, CLI precedence and bounds passed"
