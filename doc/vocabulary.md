# Vocabulary and experts

To build a smaller checkpoint, follow [Prune routed experts](expert-pruning.md)
from collecting prompts through testing a mask and checking the export.

## Inspect tokens

```sh
./cfllm help inspect
./cfllm inspect --languages etc/qwen4.toml
./cfllm inspect --vocab '0-255,latin,common' etc/gguf.toml --limit 30
./cfllm inspect --vocab 'greek,japanese' --languages etc/sophon-flash.toml
./cfllm -j inspect --special etc/gemma4.toml
```

Use `--vocab` alone for the full listing. Each row has the original ID,
script group, type and decoded text. JSON also includes the tokenizer's
stored spelling and named roles. `--languages` (also `--groups`) shows
counts, percentages and examples for groups present in the selection.
`--limit N` limits displayed rows or examples per group. The totals always
cover the entire selection.

Combine inclusive ID ranges, individual IDs and group names with commas.
Apply them left to right. A leading `!` starts with all tokens and removes
the matching IDs. Quote exclusions in a shell, for example
`'all,!han,!cyrillic,!500-599'`. Named control IDs, added tokens, reserved
slots and other special entries are always retained, even inside excluded
ranges. Token IDs belong to the selected checkpoint. Compact tokenizers can
use different IDs.

## Vocabulary groups and aliases

Run `./cfllm help inspect` without a model to see all 24 groups and 12
aliases defined in [src/vocabulary.c](../src/vocabulary.c). `--vocab`
accepts group names and aliases regardless of case. `--languages` labels
each row with the group name. The classifier uses approximate Unicode
ranges, so a group can include several languages.

For example, the full `etc/qwen4.toml` tokenizer has `greek`, `han` and
`kana` tokens. The compact `etc/qwen4-exuo.toml` tokenizer has none of
these, so they disappear from its summary.

| Group | Aliases | Examples or meaning |
|---|---|---|
| `special` | | Protected entries, always kept |
| `bytes` | | Byte tokens and incomplete or invalid UTF-8 |
| `common` | | Spaces, ASCII digits, punctuation and many symbols |
| `mixed` | | Multiple scripts in one token, such as `日本ご` |
| `other` | | Characters outside the recognized ranges |
| `latin` | `english` | `A`, `ñ`, `é` |
| `greek` | | `α`, `Ω`, `Ἀ` |
| `cyrillic` | `russian`, `ru` | `Я`, `ж` |
| `hebrew` | | `א` |
| `arabic` | | `ع` |
| `devanagari` | `hindi`, `hi` | `क` |
| `bengali` | | `ক` |
| `gurmukhi` | | `ਕ` |
| `gujarati` | | `ક` |
| `odia` | | `କ` |
| `tamil` | | `க` |
| `telugu` | | `క` |
| `kannada` | | `ಕ` |
| `malayalam` | | `ക` |
| `sinhala` | | `ක` |
| `thai` | | `ก` |
| `han` | `chinese`, `zh` | Han characters, including Japanese kanji such as `日` |
| `kana` | | Japanese hiragana (`あ`) and katakana (`ア`) |
| `hangul` | `korean` | `한` |

These aliases select multiple groups.

| Alias | Groups selected |
|---|---|
| `japanese` | `han`, `kana` |
| `indic`, `indian` | `devanagari`, `bengali`, `gurmukhi`, `gujarati`, `odia`, `tamil`, `telugu`, `kannada`, `malayalam` |
| `all` | Every group |

For example, `--vocab 'greek,japanese'` selects `greek`, `han` and `kana`
plus protected entries. It includes Han characters shared with Chinese.
If a single token combines kanji and kana, it falls under `mixed`.
Adding `mixed` includes every script combination.

## Select output tokens

```sh
./cfllm --vocab 'latin,common,bytes' chat etc/sophon-flash.toml
./cfllm --vocab '0-4095,russian' -n 16 run etc/qwen4.toml 'Привет'
./cfllm --vocab 'all,!han,!kana' etc/qwen4.toml
```

The same selection syntax works with local generation. A single decimal
number still means a [row budget](serving.md#limit-the-output-vocabulary)
on models that support it. Use `id:123` or `123-123` for exactly one ordinary
token. The input tokenizer stays intact. A selection restricts output IDs,
including during sampling and speculative verification. Special tokens can
still win or end generation, and byte fragments can combine into characters
from other scripts. A script filter cannot guarantee the language of a reply.

Qwen4 skips output pages with no selected IDs, then excludes the remaining
unwanted rows from the scores. Other native decoders can still compute
the full projection before filtering, which may cost more than normal
greedy decoding. An overly narrow selection can make a schema impossible
or leave no visible text.

## Find out which tokens reach each expert

```sh
./cfllm inspect --experts etc/qwen4-exuo.toml
./cfllm inspect --expert-vocab etc/qwen4.toml --layer 2 --limit 4
./cfllm inspect --experts etc/qwen4.toml --prompt 'Hello 汉字 мир नमस्ते' --layer 0
./cfllm inspect --experts etc/qwen4.toml --ids 248045,32-35,248046 --layer 0
./cfllm -j inspect --experts etc/qwen4.toml --file sample.txt --vocab 'all,!han'
```

`--experts` reads the layer widths and routed expert IDs without running
the decoder. IDs are local to a layer. In a compact snapshot the numbering
can differ from the original. Shared feed-forward blocks are separate.

Add `--prompt TEXT` or `--file PATH` (`-` reads stdin) for a forward pass.
`--expert-vocab` supplies a small multilingual example when you omit the
prompt. A probe takes up to 8192 tokens and reads at most 1 MiB of text.
Use `--layer N` and `--expert N` to narrow the report. The text view shows
the six most frequent pieces per expert, with ties in ID order.
`--limit 0` or JSON shows all observed pieces.

Use `--ids` to feed an exact sequence of token IDs, including controls
from `inspect --special`. Commas preserve order and repeats. Ranges expand
in ascending order. The probe treats the sequence as one context and adds
no chat template. The example uses Qwen4's start and end markers. Check
their IDs first on another checkpoint. `--vocab` still decides which hits
count as kept.

**Hits** counts input positions routed to each expert. **Kept** counts
hits whose token survives the optional `--vocab` selection, including
special tokens. Both columns use the same unfiltered forward pass.
Qwen4 uses the full top eight with raw text. Flash and Inkling use raw
text too. Inkling counts repeated visits to a physical layer. GPT-OSS
includes the Harmony prompt wrapper. Use `--cuda` or `--hip` for GPT-OSS,
`--cpu` or `--cuda` for Qwen4. Flash probes use host routing even with
accelerated projections.

A token can take different routes in different contexts. An unobserved
expert has no evidence in this sample. Compare multiple representative
texts before excluding experts and check answer quality on held-out text.

## Find candidates for removal

```sh
./cfllm inspect --experts etc/qwen4.toml --file sample.txt --vocab 'all,!han' --suggest-drop 10 > drops.txt
cat drops.txt
./cfllm --drop-experts @drops.txt run etc/qwen4.toml 'Hello'
```

`--suggest-drop N` needs an explicit corpus, prompt or ID sequence and a vocabulary
selection. An expert qualifies only with at least N observed hits and zero
kept hits. A single observed special token rules it out. Within each layer
the list starts with the most hits, breaking ties by ID, and leaves at least
the model's normal top-k available. An empty line means no candidates.
Review the list before applying it to the same checkpoint. Use plain output
for the file, or read the `drop_experts` string from JSON.

## Trim routing during inference

```sh
./cfllm --expert-top 4 --drop-experts 0:3,2:14-17 chat etc/qwen4.toml
./cfllm inspect --experts --layer 2 --drop-experts 2:14-17 --prompt 'Hello' etc/qwen4.toml
./cfllm bench --expert-top 4 --no-dflash --no-mtp etc/qwen4.toml 'Hello'
```

`--drop-experts` excludes IDs from the router. A prefix such as `2:`
limits a term to one layer. Unqualified IDs apply in every routed layer.
The next highest scoring available experts take their places. Keep at least
the requested width in every layer. This can reduce the working set, but
rerouting alone evaluates the same number of experts.

`--expert-top N` caps the number actually evaluated at each position.
Qwen4 supports 4, 6 or 8. Its mass threshold still applies before the cap.
GPT-OSS, native Inkling and Flash support 1 through the model's top-k.
Weights are renormalized for the survivors. The shared block and any
separate draft model are unchanged. Flash uses staged projections for
CUDA with these options. GPT-OSS requires CUDA or HIP.

Both options are approximate. They apply to local run, chat, server,
benchmark and probe commands, and leave the weights on disk unchanged.
Use a full-width reference when measuring quality and speed. Fewer routed
experts can change text or even slow down a backend that needs extra transfers.

## Export a smaller Qwen4 target

```sh
./cfllm compact --drop-experts @drops.txt etc/qwen4.toml ./smaller
./cfllm inspect --experts ./smaller/profile.toml
./cfllm -n 16 run ./smaller/profile.toml 'Hello'
```

For Qwen4 NVFP4 snapshot profiles, `compact` writes a new directory using
Python 3.11+ and its standard library. The source remains untouched. Allow
space for all surviving weights, including unchanged embeddings. The exporter
removes the specified experts and their router rows, retaining at least eight
per layer. It copies the tokenizer and vocabulary maps. Embedded MTP weights
stay intact unless you [remove dedicated weights](expert-pruning.md#remove-dedicated-weights)
with `--drop-caps`. The new profile references the original external draft.

Surviving experts receive contiguous IDs within each layer.
`experts.json` maps each new ID back to its original one, including after
another export. Generate a fresh exclusion list for the new checkpoint.
Compare its output with the original on the same tasks before deploying it.

## Export all routing views from one inference pass

```sh
./cfllm -j inspect --expert-report etc/qwen4.toml --prompt 'Hello world' -n 32 > routes.json
./cfllm inspect --expert-report etc/qwen4.toml --file sample.txt --layer 1 --limit 5
```

The report contains `trace`, `usage`, `pairs` and `transitions` for the
same forward pass. Check `usage.layers` for active and unobserved IDs.
Look up a candidate in `trace.routes` to see its input and the other
experts chosen with it. The generated pieces are in `generated`.

Combined text output defaults to ten trace rows and ten ranked rows per
layer or layer pair. JSON includes every match unless you give `--limit`.
The limit applies to displayed rows. Statistics use the entire selected
phase. Trace exports include token text from your input and the model's
continuation.

## Trace individual routing decisions

```sh
./cfllm inspect --expert-trace etc/qwen4.toml --prompt 'Hello мир' --layer 2
./cfllm -j inspect --experts --trace etc/qwen4.toml --ids 32-35 --expert 240
```

Each row shows one routed layer at one token position. Positions and
visits start at zero. Visits follow execution order within the position,
including repeated Inkling layers. Experts are listed in router selection
order. Weights are fractions of the selected routed block, excluding any
shared block. The text view shows percentages. JSON weights sum to one
up to rounding. Selection biases can put a smaller weight first.

`--expert N` shows complete decisions containing N, so the other choices
remain visible. Use `--layer N` to focus on one physical layer and
`--limit N` to restrict the number of rows. JSON includes the total
number of matching decisions before the display limit.

## Follow inference into the generated answer

```sh
./cfllm inspect --expert-trace etc/qwen4.toml --prompt 'The capital of Spain is' -n 16 --layer 2
./cfllm -j inspect --experts etc/qwen4.toml --prompt 'Hello' --generate 32 --phase decode
```

`--generate N` (or `-n N`) continues the probe greedily on the target.
Prompt and continuation together must fit 8192 positions. The same prompt
format as the input probe applies, including raw text on Qwen4, Inkling
and Flash. The probe bypasses speculative decoding and prefix reuse.
It feeds every generated piece, including the last one, back through the
model to record its own route. Stop IDs end the probe before that step.
The decisions at position P process the token at P and help predict P+1.

Use `--phase prompt`, `--phase decode` or the default `--phase all`.
JSON preserves absolute positions and returns the generated IDs and pieces
even when filtering by layer, expert or phase. `--vocab` labels retained
hits and leaves the continuation unconstrained. Qwen4 generation honors
the profile's adaptive expert mass. Use `--no-expert-mass` for fixed width
or `--expert-mass 82` for an explicit percentage. Prompt-only probes still
default to full width.

## Rank usage and check coverage

```sh
./cfllm inspect --expert-usage etc/qwen4.toml --file sample.txt --layer 1 -n 32
./cfllm -j inspect --experts --usage etc/qwen4.toml --prompt 'Hello мир' --vocab 'latin' -n 8
```

Each layer lists **active** experts, **unobserved** experts available to
the router, and **masked** experts disabled with `--drop-experts`. These
lists cover the entire layer for the selected phase. Ranked rows sort by
hits, then by routing weight. Text shows the top ten active experts per
layer. Use JSON or `--limit 0` for all of them. `--expert N` shows that
expert even when it had no hits.

| Column | Meaning |
|---|---|
| Prompt, Decode | Hits on prompt and generated pieces within the selected phase |
| First | Times this expert ranked first in the router's choices |
| Kept, Ctrl | Hits retained by `--vocab` and the subset on protected tokens |
| Cover | Fraction of decisions that included this expert |
| Share | Fraction of the routed weight assigned to it across all decisions |

JSON uses fractions for coverage and share. An expert with high coverage
and low share is frequently selected with small weights. Neither measure
establishes how much it affects output quality. Treat the unobserved list
as a reason to test more prompts before dropping experts.

## Find experts that run together

```sh
./cfllm inspect --expert-pairs etc/qwen4.toml --file sample.txt --layer 1 --min-hits 5 --sort lift
./cfllm -j inspect --experts --pairs etc/qwen4.toml --prompt 'Hello world' -n 32 --layer 1 --expert 57
```

A joint hit means A and B were both selected in **one router decision**.
The same token at different positions or visits produces separate decisions.
Pairs appear once, with the smaller ID first. With `--expert N`, A is always
N. The report includes all decisions in the selected phase, regardless of
the vocabulary selection.

| Metric | Interpretation |
|---|---|
| Joint | Number of decisions containing both experts |
| B given A | Joint hits divided by hits on A |
| A given B | Joint hits divided by hits on B |
| Jaccard | Fraction of decisions with either expert that used both |
| Lift | Joint frequency divided by the product of individual frequencies |

Lift above one indicates more overlap than independent selection would
predict. A frequent pair can still have lift near one. Rare pairs can have
very high lift by chance. Use `--min-hits N` to require repeated evidence.
Sort by `hits` (default), `jaccard` or `lift`. Text shows ten pairs per
layer. JSON and `--limit 0` show all matches. Co-occurrence alone cannot tell
you if one expert can replace another. Test exclusions on held-out examples.

## Follow a token between layers

```sh
./cfllm inspect --expert-transitions etc/qwen4.toml --layer 1 --expert 57 --prompt 'Hello world' -n 16
./cfllm -j inspect --experts --transitions --cuda inkling:sq15 --layer 17 --file sample.txt --limit 5
```

Here A belongs to the source layer and B to the next routed layer at
the **same position**. Each source choice is paired with each destination
choice. Dense layers are skipped and the last layer never connects to
the next token. Equal expert numbers in different layers identify
different weights. `--layer` and `--expert` select the source.

JSON records `layer` and `next_layer` for each observed transition.
Recurrent visits can lead to different destinations. Each ordered layer
pair has its own counts, probabilities and display limit. The same
`--min-hits` and `--sort` options apply. These are associations along the
forward pass. The model combines contributions before the next router
makes its own selection.

## Inspect model capabilities

```sh
./cfllm inspect --caps etc/qwen4.toml
./cfllm inspect --cap tools etc/gemma4.toml
./cfllm inspect --caps glm-4.6v-flash --mmproj glm-4.6v-flash:mmproj
./cfllm -j inspect --caps etc/qwen4-exuo.toml
```

Compare protected tokenizer markers with dedicated tensor counts and
payload sizes. The inventory recognizes common control spellings and
module names in GGUF and SafeTensors. It needs no GPU. Zero means no
matching evidence in the files inspected. Check the [API guide](api.md)
for the features the local decoder implements.

Image and video can use the same vision encoder. Audio and voice separate
audio markers from speech synthesis (TTS). Tools, chat, thinking and
fill-in-the-middle (FIM) can use shared text weights. MTP counts embedded
multi-token prediction weights. The external draft stays outside the
inventory. Include an external GGUF projector explicitly with `--mmproj`.

The text table shows one example per row by default. Use `--cap NAME` for
a single row with every marker or `--limit 0` for all rows with all markers.
JSON lists every matching ID and spelling by default. Its `bytes` field
is `null` for a GGUF tensor encoding of unknown size.

## Find experts that process capability markers

```sh
./cfllm inspect --experts --cap tools etc/qwen4.toml
./cfllm inspect --expert-vocab --cap voice etc/qwen4.toml --layer 1
./cfllm -j inspect --expert-report --cap tools etc/qwen4.toml --ids 32,248058,33,248059
```

With no input, the probe feeds the matching protected IDs in tokenizer
order as one synthetic sequence. The short table ranks experts in each
layer by hits and then weight. For example, `67×4` means expert 67 ran
four times. Use `--limit 0` to expand it or `-j` for full usage records.

With `--ids`, `--prompt` or `--file`, inference sees the full context.
Only positions containing a matching marker contribute to the report.
The example uses the full Qwen4 tool call delimiters at positions 1 and
3. Check `--cap tools` on your own model before reusing IDs. Raw text
can tokenize a literal marker into ordinary pieces. JSON includes
`capability`, `marker_positions` and `synthetic`. Layer, phase and expert
filters work as in the other reports.

These are routes for control tokens. An image placeholder supplies no
pixels and a voice marker supplies no audio. For tools, compare against
a full formatted call including arguments and the response without the
marker filter. Protect the routes your application needs in the
[pruning experiment](expert-pruning.md). Shared marker hits alone cannot
establish an expert's sole function.

## Trace a Qwen4 conversation

```sh
request=tests/data/qwen4-tool-history.json
./cfllm inspect --experts etc/qwen4.toml --chat "$request" --tool-calls --layer 1
./cfllm -j inspect --expert-report etc/qwen4.toml --chat "$request" --tool-calls --layer 1
./cfllm inspect --expert-trace etc/qwen4.toml --chat "$request" -n 32 --phase decode --layer 1
```

`--chat FILE` renders a [chat request](../tests/data/qwen4-tool-history.json)
with Qwen4's native template, including system instructions, tool definitions
and conversation history. Use `--chat -` for standard input. Supply a
conversation ending with a user message or tool result. The probe supports
the native `auto` and `none` tool choices. Use `-n` to request greedy
generation. The probe runs locally without executing any function.

| Filter | Positions included |
|---|---|
| No filter | All tokens, including tool definitions and results |
| `--cap tools` | Tool control IDs, including the example in the system prefix |
| `--tool-calls` | Each assistant call from its opening marker to its closing marker, including name and arguments |

The call filter skips the example in the system prefix. It includes a
partial call if generation stops before the closing marker. Combine with
`--phase prompt` for previous calls or `--phase decode` for new ones.
JSON includes `prefix_tokens` and, with the filter, `tool_positions`.
To find experts that also handle plain text, compare the same layer
with a second conversation without tools.

## Disable Qwen4 capabilities during inference

```sh
./cfllm --drop-caps vision,audio,voice,tools chat etc/qwen4.toml
./cfllm --drop-caps tools -p 8184 etc/qwen4.toml
```

For Qwen4 snapshots, `--drop-caps` suppresses generation of matching
control IDs. The server removes `tools` from its model listing and rejects
tool declarations, calls and results when tools are disabled. Ordinary
text can still describe a tool or spell out XML. This setting leaves the
tokenizer, prompt IDs, named stop tokens, experts and files intact.

Set `drop_caps = "vision,audio,voice,tools"` under `[snapshot]` to persist
the choice. CLI exclusions add to the profile. Check `inspect --caps`
for disabled rows or the JSON `disabled` field. The accepted names are
`tools`, `image`, `video`, `vision` (both image and video), `audio`, `voice`
and `mtp`. Disabling MTP prevents the embedded draft from running.
To combine marker suppression with `--vocab`, use an ID or group selection.
A numeric row budget uses a different page selection policy.
