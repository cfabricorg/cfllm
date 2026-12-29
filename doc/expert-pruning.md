# Prune routed experts

Start with a workload you can grade. Measure which experts it uses, try a
small exclusion list on the original model, then export only the changes
that pass your tests. Keep the original profile and weights for rollback.
For a text-only deployment, first check whether you can
[remove dedicated weights](#remove-dedicated-weights) without pruning
any language experts.

| Goal | Option | Effect |
|---|---|---|
| Test a removal | `--drop-experts` | Routes around the listed experts in memory. The next eligible experts take their places. |
| Evaluate fewer experts per token | `--expert-top 4` or `6` on Qwen4 | Changes the work per position. Benchmark it separately. |
| Save disk space | `compact --drop-experts` | Writes a new Qwen4 NVFP4 target without those experts and router rows. |
| Remove a component | `compact --drop-caps` | Omits dedicated tensors and saves the disabled capabilities in the new profile. |

A smaller file can still take the same time to generate an answer. On the
[full Qwen4 snapshot](../etc/qwen4.toml), each removal saves 1,773,592
bytes of tensor data including its router row. Saving 1 GiB takes about
606 removals across the model. The embeddings, shared blocks and vocabulary
stay the same.

Run the examples from the repository root in one Bash session with
[Qwen4 installed](qwen4.md#check-the-model-files), jq and Python 3.11+.
See the [routing reference](vocabulary.md#trim-routing-during-inference)
for other models that support runtime exclusions.

## 1. Decide what to protect

Suppose you need Python and structured output, and can tolerate worse
Chinese prose. Prepare three sets of independent examples.

- **Keep** real requests, good replies, system instructions, tool calls and
  results. Include code comments, names, mixed scripts and long conversations.
- **Other** examples of what you can afford to lose. Use several contexts
  for each task. Keep unrelated tasks in separate experiments.
- **Test** unseen requests with expected results. Set a pass rule before
  choosing experts, such as passing all existing unit tests and producing
  valid JSON with the required fields. Reserve a final set for the export.

This tiny example demonstrates the commands. Four prompts give very
little evidence about a production workload. Reports may contain private
text. Use a fresh directory for each experiment.

```bash
model=etc/qwen4.toml
work=$(mktemp -d)
echo "$work"
./cfllm -j inspect --experts "$model" > "$work/layers.json"
./cfllm -j inspect --special "$model" > "$work/special.json"
jq '[.layers[].count] | add' "$work/layers.json"

printf '%s\n' 'def clamp(value, low, high):' > "$work/keep-1.txt"
printf '%s\n' 'Return JSON with keys "path" and "line" for the error in parser.py on line 73.' > "$work/keep-2.txt"
printf '%s\n' '春天来了，山上的积雪开始融化，河水慢慢上涨，田野里的花朵也开了。' > "$work/other-1.txt"
printf '%s\n' '秋天到了，山林里的树叶变成金黄色，孩子们在河边收集落叶，准备做一幅画。' > "$work/other-2.txt"
```

## 2. Record both prompts and replies

Add more `keep-*.txt` and `other-*.txt` files before running the loop.
Each file is one raw context. Stay within 1 MiB and 8192 tokens including
the continuation. Increase `-n 16` to cover realistic replies. Experts can
first appear during generation. Keep all eight router choices fixed here
so that the profile's adaptive threshold does not affect the comparison.

```bash
keep='all,!han'
for file in "$work"/keep-*.txt "$work"/other-*.txt; do
  ./cfllm -j inspect --expert-usage "$model" --no-expert-mass \
    --file "$file" -n 16 --vocab "$keep" > "${file%.txt}.json"
done
controls=$(jq -r '[.tokens[].id] | join(",")' "$work/special.json")
./cfllm -j inspect --expert-usage "$model" --no-expert-mass \
  --ids "$controls" > "$work/keep-controls.json"
```

In `inspect`, `--vocab` labels each routed input piece. The continuation
remains unrestricted. Han characters occur in several languages. Use
[script groups or ID ranges](vocabulary.md#vocabulary-groups-and-aliases)
as evidence about the sample. An expert can serve many languages and tasks.

Special tokens always count as kept. The extra probe feeds the exact IDs
as one synthetic sequence. Qwen4 text probes add no chat template. To
protect actual conversations, save one chat request per `keep-*.chat`
file. For example, run this optional step before building the shortlist.

```bash
cp tests/data/qwen4-tool-history.json "$work/keep-weather.chat"
for file in "$work"/keep-*.chat; do
  ./cfllm -j inspect --expert-usage "$model" --no-expert-mass \
    --chat "$file" -n 16 > "$file.json"
done
```

Use the whole conversation for protection. To see which experts process
the function name and arguments, use the
[tool call filter](vocabulary.md#trace-a-qwen4-conversation) separately.

## 3. Shortlist candidates

For one file, `inspect --experts` with
[`--suggest-drop 3`](vocabulary.md#find-candidates-for-removal) lists
experts with at least three hits and zero kept hits in that file. For
multiple files, require that evidence in **every** other example and
reject any expert seen in **any** keep example, including generated tokens
and controls. Use the complete JSON reports without display limits.

```bash
python3 - "$work" > "$work/candidates.txt" <<'PY'
import json
from pathlib import Path
import sys

work = Path(sys.argv[1])

def usage(path):
    report = json.loads(path.read_text())
    return {(layer["layer"], row["expert"]): row
            for layer in report["layers"] for row in layer["experts"]}

wanted = set(usage(work / "keep-controls.json"))
for path in work.glob("keep-*.txt"):
    wanted.update(usage(path.with_suffix(".json")))
for path in work.glob("keep-*.chat"):
    wanted.update(usage(Path(str(path) + ".json")))
other = [usage(path.with_suffix(".json")) for path in work.glob("other-*.txt")]
if len(other) < 2 or not any(work.glob("keep-*.txt")):
    raise SystemExit("Need keep examples and at least two other examples")
common = set.intersection(*(set(report) for report in other))
for layer, expert in sorted(common - wanted):
    rows = [report[layer, expert] for report in other]
    if all(row["hits"] >= 3 and row["selected"] == 0 for row in rows):
        print(f"{layer}:{expert}")
PY
wc -l "$work/candidates.txt"
head "$work/candidates.txt"
```

Three hits is a demonstration threshold. Raise it for longer samples.
An empty list is a valid result. Stop here and gather more evidence.
Experts that never ran have unknown roles.

## 4. Review one expert and test the mask

For a nonempty list, start with one candidate. Its order here is by
layer and ID. Check both example files and look at the actual pieces.

```bash
candidate=$(head -n 1 "$work/candidates.txt")
layer=${candidate%:*}
id=${candidate#*:}
./cfllm inspect --expert-report "$model" --no-expert-mass --vocab "$keep" \
  --file "$work/other-1.txt" -n 16 --layer "$layer" --expert "$id" --limit 5
```

In one full Qwen4 run with the two text examples and control probe,
`0:68` had five hits in each other example and none in the keep probes.
One hit was on the generated piece `来了`.
Expert 79 ran alongside 68 on all five hits in the first example. That
pair count shows co-activation. Only testing a removal can tell you
whether other experts compensate. Treat these IDs as examples.

To try the reviewed candidate, write one comma-separated line. In a larger
batch, `1:57,2:14-16` would exclude one expert in layer 1 and three in
layer 2. **A bare ID applies to every routed layer.** Leave at least eight
experts per layer for a Qwen4 export.

```bash
printf '%s\n' "$candidate" > "$work/drop.txt"
./cfllm -j inspect --expert-usage "$model" --no-expert-mass \
  --drop-experts "@$work/drop.txt" --file "$work/other-1.txt" -n 16 \
  --layer "$layer" | jq '.layers[0] | {masked,active}'

fixed=(--no-expert-mass --no-tensor-cores --no-dflash --no-mtp -n 32)
test_prompt='Write a Python function is_even(n) that returns a boolean.'
./cfllm -q "${fixed[@]}" run "$model" "$test_prompt" > "$work/base.txt"
./cfllm -q "${fixed[@]}" --drop-experts "@$work/drop.txt" \
  run "$model" "$test_prompt" > "$work/masked.txt"
diff -u "$work/base.txt" "$work/masked.txt"
```

Confirm the excluded ID moved from `active` to `masked` on a prompt that
used it. The short output comparison checks for changes. For quality,
allow complete answers and grade both runs on every test task. Check
multi-turn chat, stopping, tool arguments and responses with the templates
you deploy. Repeat with your usual routing and draft settings.

Grow the list in small batches. Retest the **whole** mask each time.
If quality drops, undo the last batch, split it in half and retry.
Reprobe with the accepted mask to see where work moved. Keep a record
of the source revision, mask, scores and timings for each passing batch.

## 5. Export and verify

Preview the exact tensor payload for the reviewed mask. The planner
uses the same shard headers and router rows as the exporter. It writes
no model files.

```bash
./cfllm inspect --prune-plan "$model" --drop-experts "@$work/drop.txt"
```

Allow space for a second copy of the surviving weights. A one-expert
trial still needs nearly the full 47 GB. Choose a new directory. The
export leaves the original intact and references its external draft.

```bash
mkdir -p "$HOME/models"
df -h "$HOME/models"
small="$HOME/models/qwen4-pruned-01"
./cfllm compact --drop-experts "@$work/drop.txt" "$model" "$small"
./cfllm -j inspect --experts "$small/profile.toml" > "$work/small.json"
jq '[.layers[].count] | add' "$work/layers.json" "$work/small.json"
du -sh "$small"
./cfllm -q "${fixed[@]}" run "$small/profile.toml" "$test_prompt" > "$work/export.txt"
diff -u "$work/masked.txt" "$work/export.txt"
```

The example removes one of 10,240 routed experts. Check the reported
payload savings and investigate any difference from the masked run.
**Do not reuse the mask on the export.** IDs change. In
`experts.json`, `new_to_old[layer][new_id]` gives the original ID.
Start a fresh inventory and probes for another round of pruning.

```bash
for profile in "$model" "$small/profile.toml"; do
  echo "$profile"
  ./cfllm bench "${fixed[@]}" --warmup --repeat 3 "$profile" "$test_prompt"
done
```

Compare token counts, `median_decode_tok_s` and `median_wall_s` across
profiles. Each benchmark checks repeatability within that run. Regrade
the exported model on your reserved examples and
[benchmark the serving workload](testing.md#benchmark-generation)
before switching profiles. If it misses your targets, keep the original
and try a smaller batch.

## Remove dedicated weights

Start with the model's [capability inventory](vocabulary.md#inspect-model-capabilities).
Look for rows with a nonzero payload. Compare the markers with the
[experts that process them](vocabulary.md#find-experts-that-process-capability-markers).

```bash
model=etc/qwen4.toml
./cfllm inspect --caps "$model"
./cfllm inspect --cap tools "$model"
./cfllm inspect --experts --cap tools "$model" --layer 1
./cfllm -j inspect --expert-report --cap image "$model" --layer 0
```

| Exclusion | What can be removed |
|---|---|
| `image` or `video` | The corresponding markers are suppressed during generation. A separate encoder can be removed. The shared vision tower stays available to the other input. |
| `vision` or `image,video` | Both inputs and the shared vision tower. The full Qwen4 profile has 333 vision tensors totaling about 852 MiB. Exuo has already removed these. |
| `audio` or `voice` | Dedicated audio or speech synthesis modules when present. Full Qwen4 has only markers for these. |
| `tools` | Tool requests and tool control output. Qwen4 handles tool use in its text model and has no separate tool weights. |
| `mtp` | The embedded multi-token prediction module, about 1,638 MiB in full Qwen4. The external DFlash2 draft is independent. |

Try a reversible setting before exporting. This example keeps tool use
and DFlash2. Use `vision,audio,voice,mtp,tools` for a deployment that also
rejects tool calls. The list applies to Qwen4 NVFP4 snapshot profiles.

```bash
caps=vision,audio,voice,mtp
./cfllm inspect --prune-plan "$model" --drop-caps "$caps"
./cfllm --drop-caps "$caps" chat "$model"
mkdir -p "$HOME/models"
small="$HOME/models/qwen4-text-01"
./cfllm compact --drop-caps "$caps" "$model" "$small"
./cfllm inspect --caps "$small/profile.toml"
./cfllm chat "$small/profile.toml"
```

Allow space for all surviving weights. The export keeps the tokenizer
and special IDs intact. Check for `[disabled]` in the listing, or
`disabled: true` in JSON, and confirm the new tensor counts. When no
tensor can be removed, the command writes just a profile pointing to
the original files and reports zero bytes saved. Keep those files.

To combine this with the reviewed mask from step 4, pass both options
in a single export. Use the same options on the source for comparison.

```bash
./cfllm -j inspect --prune-plan "$model" --drop-caps "$caps" \
  --drop-experts "@$work/drop.txt" > "$work/plan.json"
jq '{saved_bytes, capability_bytes, expert_bytes, payload_after}' "$work/plan.json"
./cfllm compact --drop-caps "$caps" --drop-experts "@$work/drop.txt" \
  "$model" "$HOME/models/qwen4-text-pruned-01"
```

The plan counts the shared vision weights once. For example, on full
Qwen4, removing vision, MTP and one routed expert saved 2,612,165,624
payload bytes. Headers and tokenizer files contribute separately to disk
usage. A zero-byte plan sets `profile_only` to true.

Marker routing describes how the decoder handles a placeholder. Removing
all experts that handled it can also damage code or ordinary conversation.
Repeat the held-out tests in steps 4 and 5 for the combined export.
