#!/bin/sh
# Match committed prompt IDs across turns. Keep the tool checkpoint after edits.
set -eu
cd "$(dirname "$0")/.."
port=$((31000+$$%8000))
dir=$(mktemp -d)
case "${2:---dflash}" in
    --dflash) method=DFlash2 ;;
    --mtp) method=MTP ;;
    *) exit 2 ;;
esac
./cfllm --cuda -j "${WORKERS:-1}" "${2:---dflash}" -p "$port" "${1:-etc/qwen4-exuo.toml}" 2>"$dir/server.log" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -rf "$dir"' EXIT
base=http://127.0.0.1:$port/v1
for attempt in $(seq 1 600); do
    kill -0 "$pid" || { cat "$dir/server.log"; exit 1; }
    if curl --noproxy '*' -fsS "$base/models" 2>/dev/null | grep -q qwen4; then break; fi
    sleep 0.1
done
chat() {
    jq -nc --arg fn "$1" --arg prompt "$2" --argjson limit "${3:-8}" '{
        model:"qwen4",temperature:0,max_tokens:$limit,
        tools:[{type:"function","function":{name:$fn,description:("Example tool. " * 24),
          parameters:{type:"object",properties:{}}}}],
        messages:[{role:"user",content:$prompt}]}' |
        curl --noproxy '*' -fsS --max-time 180 "$base/chat/completions" \
            -H 'Content-Type: application/json' --data-binary @- |
        jq -ce 'select(.usage.completion_tokens>0)'
}
chat lookup 'Repeat red, green, blue and yellow twice in a row.' >"$dir/cold"
chat lookup 'What is two plus two? Explain how to add two numbers.' >"$dir/other"
chat lookup 'Repeat red, green, blue and yellow twice in a row.' >"$dir/warm"
jq -e '.usage.prompt_tokens_details.cached_tokens == 0' "$dir/cold" >/dev/null
jq -e '.usage.prompt_tokens_details.cached_tokens >= 128' "$dir/other" >/dev/null
jq -es '.[0].choices == .[1].choices and .[1].usage.prompt_tokens_details.cached_tokens >= 128' \
    "$dir/cold" "$dir/warm" >/dev/null
if [ "$method" = DFlash2 ]; then
    # Alternating instructions with the same tools should not evict both
    # conversations. Re-score the final hidden row on an exact hit.
    jq -es '.[1].usage.prompt_tokens_details.cached_tokens ==
              .[0].usage.prompt_tokens and .[1].timings.prompt_n == 0 and
            .[1].usage.prompt_tokens_details.cached_tokens >
              .[2].usage.prompt_tokens_details.cached_tokens' \
        "$dir/cold" "$dir/warm" "$dir/other" >/dev/null
    # After an intervening question, verify six guesses plus the bonus
    # in one target pass for this eight-token reply.
    grep -q '^DFlash2 used 1 history blocks' "$dir/server.log"
    grep -q '^DFlash2 blocks=1 proposed=6 accepted=6 corrections=0 bonus=1 tiles=1 ' "$dir/server.log"
    # Keep the whole greedy proposal across a topic switch and a
    # shorter retry. Verify all 24 remaining outputs together.
    list='List the integers from 1 to 50, separated by commas. No other words.'
    chat lookup "$list" 25 >"$dir/list"
    chat lookup 'Name an animal.' >/dev/null
    chat lookup "$list" 8 >/dev/null
    chat lookup "$list" 25 >"$dir/long"
    jq -es '.[0].choices == .[1].choices and .[1].timings.prompt_n == 0 and
            .[1].usage.completion_tokens == 25' "$dir/list" "$dir/long" >/dev/null
    # Force both full prompt checkpoints out. The same 24 IDs can
    # still be proposed, but only the tool header counts as cached.
    chat lookup 'Which city is in Italy?' >/dev/null
    chat lookup 'Name a tree.' >/dev/null
    chat lookup "$list" 25 >"$dir/reloaded"
    jq -es '.[0].choices == .[1].choices and .[1].timings.prompt_n > 0 and
            .[1].usage.prompt_tokens_details.cached_tokens >= 128' \
        "$dir/list" "$dir/reloaded" >/dev/null
    if grep -q 'Tensor Cores: BF16' "$dir/server.log"; then
        test "$(grep -c '^DFlash2 blocks=1 proposed=23 accepted=23 corrections=0 bonus=1 tiles=1 ' "$dir/server.log")" -ge 2
    else
        test "$(grep -c '^DFlash2 blocks=3 proposed=21 accepted=21 corrections=0 bonus=3 tiles=3 ' "$dir/server.log")" -ge 2
    fi
fi
chat search 'Say hello.' >"$dir/changed"
jq -e '.usage.prompt_tokens_details.cached_tokens == 0' "$dir/changed" >/dev/null

# Extend a plain conversation without a session ID. MTP must replay
# the last partial tile to supply the next ID for its shifted inputs.
turn() {
    jq -nc --arg start "$1" --arg answer "$2" '{
        model:"qwen4",temperature:0,max_tokens:8,
        messages:([{role:"user",content:($start + (" blue" * 27) + ". Say hello.")}] +
          (if $answer=="" then [] else [{role:"assistant",content:$answer},
             {role:"user",content:"Say goodbye."}] end))}' |
        curl --noproxy '*' -fsS --max-time 180 "$base/chat/completions" \
            -H 'Content-Type: application/json' --data-binary @- |
        jq -ce 'select(.usage.completion_tokens>0 and
            .timings.prompt_n + .usage.prompt_tokens_details.cached_tokens == .usage.prompt_tokens)'
}
turn Red "" >"$dir/first"
turn Red "Edited answer." >"$dir/extended"
turn Green "Edited answer." >"$dir/edit"
if [ "$method" = DFlash2 ]; then
    turn Red "Edited answer." >"$dir/revisit"
    jq -es '.[0].choices == .[1].choices and .[1].timings.prompt_n == 0' \
        "$dir/extended" "$dir/revisit" >/dev/null
    # Evict both short checkpoints before taking a fresh reference.
    turn Blue "Edited answer." >/dev/null
    turn Yellow "Edited answer." >/dev/null
fi
turn Red "Edited answer." >"$dir/fresh"
jq -es --arg method "$method" '.[0].usage.prompt_tokens_details.cached_tokens == 0 and
    .[1].usage.prompt_tokens_details.cached_tokens ==
      (.[0].usage.prompt_tokens | if $method=="MTP" then ((.-1)/8|floor)*8 else . end) and
    .[2].usage.prompt_tokens_details.cached_tokens == 0 and
    .[3].usage.prompt_tokens_details.cached_tokens == 0 and
    .[1].choices == .[3].choices' "$dir/first" "$dir/extended" "$dir/edit" "$dir/fresh" >/dev/null
expected=8
if [ "$method" = DFlash2 ]; then expected=18; fi
test "$(grep -c "^$method blocks=" "$dir/server.log")" = "$expected"
echo "$method prompt reuse, edits and tool changes passed"
