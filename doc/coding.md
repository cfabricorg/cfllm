# Coding with a local model

Use the [Qwen3 coding profile](../etc/gpu/qwen3-code.toml) with the
[8B NVFP4 checkpoint](tune.md#inspect-the-qwen3-reference-checkpoint).
Set `weights` to the directory containing the model and tokenizer.
Start the worker from the repository root.

```sh
./cfllm etc/gpu/qwen3-code.toml
```

Point the client at `http://127.0.0.1:8183/v1` and choose `qwen3-8b`.
Use greedy generation for the draft path. The profile enables CUDA
Tensor Cores, which can change predictions near a tie. Use one worker
per trusted client. The worker keeps a bounded history in memory, and
exiting clears the live history. The six [reviewed Gemma tool
examples](../tests/data/coding-tools.jsonl) remain read-only.

## Keep the reusable parts stable

- Send the same tool declarations, descriptions and property order on each
  turn. Keep the system message stable. Put new file contents and the
  current request after the common prefix so the worker can reuse KV.
- Give the client an explicit policy for choosing between a search and
  an edit. The [example instructions](../tests/data/code-instructions.txt)
  ask for a direct edit on an explicit replacement request. Adjust this
  for clients that require a read first. Validate paths, current file
  contents and permissions before applying any proposed change.
- For small edits, include the relevant source verbatim. The worker can
  propose unchanged lines from the current prompt again once four emitted
  tokens match. The model checks the proposal and supplies a correction
  at the first mismatch. For a large file, asking for a small replacement
  can save generating the entire file.
- `learn_from` imports examples as drafts in the student's tokenizer.
  `learn = true` also learns from completed replies. Both leave the model
  weights unchanged. To test the same server without either feature,
  restart it with `./cfllm --no-learn etc/gpu/qwen3-code.toml`.

## Suggest the edited source

On a greedy chat request with `--learn` or `--learn-from`, Qwen3,
Gemma 4 and Qwen4 can verify an expected reply supplied by the editor.
This works on the lookup path. Disable an auxiliary drafter such as
MTP when testing it. A matching tool draft takes precedence. The worker
encodes the hint separately, so it leaves the prompt and context offsets
unchanged. Only model-verified tokens are returned. The first mismatch
discards the rest of the proposal. Use `--no-learn` to ignore hints.

For example, an editor can send the previous file as `prediction.content`
or apply a tentative edit in memory first and send that text. The user
message must still contain the actual task and any source the model needs.

```json
{
  "model": "qwen3-8b",
  "temperature": 0,
  "messages": [
    {"role": "user", "content": "Change count to size. Return only the revised function.\n\ndef total(items):\n    count = len(items)\n    return count"}
  ],
  "prediction": {
    "type": "content",
    "content": "def total(items):\n    size = len(items)\n    return size"
  }
}
```

Without a `prediction` field, the worker can draft one literal change
from the last user message. Start with `Change X to Y`, `Rename X to Y`
or `Replace X with Y`, then put a blank line and the multiline source.
A single fenced block also works. Use simple names, numbers or quoted
literals up to 128 bytes each. The old text must occur exactly once,
outside any larger identifier. A request involving multiple occurrences,
like the example above, needs an explicit hint for this shortcut.

The worker skips malformed or oversized hints. The encoded draft must be
3–1,024 tokens and the input JSON string at most 8,192 bytes, including
quotes and escapes. For automatic edits that byte limit applies to the
entire last user message. Neither path runs a tool or applies an edit.
Run `python3 tests/prediction.py qwen3` with local weights to check stale,
incorrect and oversized hints, output limits and the opt-out. The check
also accepts `gemma4` and `qwen4`.

## Check correctness and elapsed time

Run one client against a fresh server. The first command offers all
three functions together, checks the selected function and compares
every argument, including integer types. It reports the six examples
separately from 18 requests for different paths and symbols. The second
measures exact code rewrites separately from fresh Python functions.
The checks never execute tool calls or generated code.

```sh
python3 tests/coding.py -p 8183
python3 tests/coding.py -p 8183 --code --instructions
```

The rewrite check ignores outer whitespace. The Python check accepts a
small set of reference syntax trees. Other correct solutions can fail
that check. The rate divides total completion tokens by total HTTP wall
time, including prompt processing and verification. Already verified
tokens can leave no separate decode phase.

One Thor run of the 8B profile gave the following results on the 18
new requests. Both runs passed all 24 calls. The six examples include
startup and took 5.69 s with drafts and 21.32 s with learning disabled.

| Qwen3 CUDA with Tensor Cores | Correct | Tokens | Elapsed | Tokens/s | Median latency |
|---|---:|---:|---:|---:|---:|
| Learning disabled | 18/18 | 709 | 52.92 s | 13.40 | 2.67 s |
| Reviewed examples and live learning | 18/18 | 709 | 6.70 s | 105.90 | 0.37 s |

The tool requests use repeated forms. For source output, `--code
--instructions` sends a separate [source policy](../tests/data/code-output.txt)
requesting complete definitions without Markdown. The following Thor runs
used live learning and the automatic edit shortcut, with no editor hints.

| CUDA worker | Exact rewrites | Tokens/s | Fresh Python functions | Tokens/s |
|---|---:|---:|---:|---:|
| Qwen3 8B | 3/3 | 65.39 | 2/2 | 14.88 |
| Gemma 4 31B | 3/3 | 52.37 | 1/2 | 6.38 |

Gemma used floor division on negative numerators in a ceiling-division
function. For example, its answer for `-3` divided by `2` was `-2`
instead of `-1`. The rate includes that failed response. These small
checks distinguish copying from writing new code. GPU contention can
change the times considerably.

To compare Gemma, stop the first server and run the following commands
in separate terminals. The optional `--instructions` flag sends the
client policy in the system message. On this set Gemma 4 31B chose a
search on four explicit edits without that policy. With the policy
all 24 calls matched. Verified drafts preserve the target's choice.

With the [register kernels](parallelism.md) from a build of CFabric
with indexed MMA accumulators, the 18 new calls took 12.01 s for
679 tokens (56.56 tokens/s) on Thor. The six examples took another
6.58 s. A separate interleaved comparison on a busy GPU ran the same
679 tokens twice per implementation. The register kernels took 15.97 s
and 14.86 s, compared with 24.56 s and 22.71 s for the shared-memory
fallback. Both versions returned the expected calls. Timing can vary
even with identical answers, especially when another worker is active.

```sh
./cfllm --cuda --no-mtp -c 2048 --learn --learn-from tests/data/coding-tools.jsonl etc/gemma4.toml
python3 tests/coding.py -p 8181 --instructions
python3 tests/coding.py -p 8181 --code --instructions
```

## Train the student to choose a project test

This example teaches one narrow convention. Gemma sees the
[repository test map](../tests/data/checks-context.txt) for 18 training
questions. The student sees the original requests and the teacher's
tool selections. Nine different requests have hand-authored reference
calls. They are used only for evaluation. All 27 ask for a single
`run_check` selection. No Makefile target runs.

Start `./cfllm --cuda --no-mtp -c 2048 etc/gemma4.toml` in another
terminal. Use a fresh private output directory. Review every label
before training. Validation stops on the first unexpected call.

```sh
umask 077
mkdir -p build/student
D=$(mktemp -d build/student/coding.XXXXXX)
QWEN3="$HOME/tensorrt-edgellm-workspace/qwen3-8b"
python3 tests/coding-transfer.py --prompts > "$D/prompts.jsonl"
./cfllm distill gemma4:31b "$D/prompts.jsonl" "$D/checks.jsonl" -p 8181 -n 80 \
  --teacher-system tests/data/checks-context.txt
python3 tests/coding-transfer.py --validate "$D/checks.jsonl"
python3 tests/coding-transfer.py --reference > "$D/reference.jsonl"
python3 tests/coding-transfer.py --held > "$D/held.jsonl"
```

Stop the teacher to reclaim the GPU. Use the same shell for the
remaining commands. For CPU training omit `--cuda --tensor-cores`.

```sh
./cfllm tune qwen3 "$QWEN3" "$D/checks.jsonl" "$D/checks.adapter" \
  --threads 8 --epochs 6 --cuda --tensor-cores --eval "$D/reference.jsonl"
./cfllm --cuda --tensor-cores --no-learn -n 50 run qwen3 "$QWEN3" \
  --chat-stream "$D/held.jsonl" > "$D/base.jsonl"
./cfllm --cuda --tensor-cores --no-learn --adapter "$D/checks.adapter" -n 50 \
  run qwen3 "$QWEN3" --chat-stream "$D/held.jsonl" > "$D/answers.jsonl"
./cfllm --cuda --tensor-cores --learn-from "$D/checks.jsonl" --adapter "$D/checks.adapter" -n 50 \
  run qwen3 "$QWEN3" --chat-stream "$D/held.jsonl" > "$D/verified.jsonl"
python3 tests/coding-transfer.py --score "$D/base.jsonl"
python3 tests/coding-transfer.py --score "$D/answers.jsonl"
cmp "$D/answers.jsonl" "$D/verified.jsonl"
```

In a Thor pilot, the base model selected 5/9 correct checks. The trained
rank-eight output adapter selected 8/9 and missed the request about
`nvmma.c`. Held-out loss fell from 0.0772 to 0.0399 nats per target.
Adding verified examples produced byte-identical calls in 8.0 s versus
16.3 s including process startup. This small experiment measures one
project convention. Keep the adapter separate from general coding until
you have checked unrelated tasks for regressions.

To collect the six read, search and edit examples instead, start the
teacher again and use the same review process.

```sh
python3 tests/coding.py --prompts > "$D/tools-input.jsonl"
./cfllm distill gemma4:31b "$D/tools-input.jsonl" "$D/tools.jsonl" -p 8181 -n 80 \
  --teacher-system tests/data/code-instructions.txt
python3 tests/coding.py --validate "$D/tools.jsonl"
```

For other clients use their actual function names and schemas.
See [teacher data and privacy](tune.md#distill-a-chat-teacher-into-a-smaller-model)
and [other models with verified drafts](tune.md#learn-from-completed-server-replies).
