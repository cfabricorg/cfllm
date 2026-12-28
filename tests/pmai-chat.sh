#!/bin/sh
# Linux integration test against a running Qwen4 endpoint. Requires pmai and
# util-linux script so the real incognito REPL sees an interactive terminal.
set -eu
port=${1:-8184}
case "$port" in ''|*[!0-9]*) exit 2 ;; esac
command -v pmai >/dev/null
command -v script >/dev/null
base=http://127.0.0.1:$port/v1
curl --noproxy '*' -fsS "$base/models" | grep -q '"qwen4"'
dir=$(mktemp -d)
pid=
cleanup() {
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
    rm -rf "$dir"
}
trap cleanup EXIT
cd "$dir"
export TERM=dumb PMAI_HOME="$dir" PMAI_HISTORY="$dir/history" base
mkfifo input
exec 3<>input
script -qefc 'exec pmai -i --home "$PMAI_HOME" --base-url "$base" --model qwen4 --api-key local-test --no-markdown' /dev/null <input 3>&- >output 2>&1 &
pid=$!
wait_for() {
    for attempt in $(seq 1 1200); do
        if grep -Fq 'HTTP 400' output; then echo 'pmai received HTTP 400' >&2; return 1; fi
        if grep -Fq "$1" output; then return; fi
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.1
    done
    echo "Missing REPL event: $1" >&2
    return 1
}
wait_for 'incognito>'
printf 'Remember the word cactus. Reply OK.\r' >&3
wait_for 'Thinking'
# Ignore the echoed input. Wait for a new prompt after the first response.
for attempt in $(seq 1 1200); do
    if grep -Fq 'HTTP 400' output; then echo 'First turn rejected' >&2; exit 1; fi
    if sed -n '/Thinking/,$p' output | grep -Fq 'incognito>'; then break; fi
    sleep 0.1
done
sed -n '/Thinking/,$p' output | grep -Fq 'incognito>'
printf 'Which word did I ask you to remember? Reply with only that word.\r' >&3
for attempt in $(seq 1 1200); do
    if grep -Fq 'HTTP 400' output; then echo 'Follow-up rejected' >&2; exit 1; fi
    if sed -n '/Which word did I ask/,$p' output | grep -iq cactus; then
        echo 'pmai incognito follow-up recalled the first turn'
        exit 0
    fi
    sleep 0.1
done
echo 'No recall on the second turn' >&2
exit 1
