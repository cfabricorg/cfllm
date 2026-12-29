# Train LoRA adapters

| Goal | Start here | What changes |
|---|---|---|
| Check the training loop on CPU | [TinyStories](#tinystories) | A small adapter and optimizer state |
| Collect examples from a teacher | [`distill`](#distill-a-chat-teacher-into-a-smaller-model) | Private chat JSONL for review |
| Reuse completed replies | [`--learn` or `--learn-from FILE`](#learn-from-completed-server-replies) | Verified proposals in one worker. Base weights stay fixed. |
| Adapt a smaller GGUF | [Flash students](#train-a-flash-gguf-student) | A rank-eight output adapter trained on CPU or CUDA |
| Train Qwen3-8B | [Query and value projections](#tune-qwen3-query-and-value-projections) or [output head](#tune-a-qwen3-output-adapter) | A LoRA adapter that can change answers |

For custom data, [merge conversations](#merge-chat-sources), [split related
rows together](#split-before-tokenization), then [check the tokenizer output](#prepare-qwen3-chat-and-tool-data).
Qwen3 training and [local inference](#local-qwen3-8b-inference) use the
same non-thinking template. Set `QWEN3` to your [local checkpoint directory](#inspect-the-qwen3-reference-checkpoint).

## Distill a chat teacher into a smaller model

Use sequence-level distillation when the models have different architectures
or tokenizers. Start a teacher that speaks OpenAI Chat Completions, for
example `./cfllm etc/gemma4.toml` on port 8181. Then in another terminal
run the following example with a fresh private directory and a local
[Qwen3-8B NVFP4 checkpoint](#inspect-the-qwen3-reference-checkpoint).

```sh
umask 077
mkdir -p build/student
./cfllm distill gemma4:31b tests/data/distill-prompts.jsonl build/student/answers.jsonl -p 8181 -n 64
# Review the teacher answers before training
./cfllm split build/student/answers.jsonl build/student/train.jsonl build/student/dev.jsonl --percent 25
./cfllm prepare qwen3 "$QWEN3" build/student/train.jsonl
./cfllm tune qwen3 "$QWEN3" build/student/train.jsonl build/student/qwen.adapter \
  --epochs 4 --threads 8 --eval build/student/dev.jsonl
./cfllm eval qwen3 "$QWEN3" build/student/dev.jsonl --adapter build/student/qwen.adapter --threads 8
./cfllm --adapter build/student/qwen.adapter etc/gpu/qwen3.toml
```

Only `distill` needs the teacher. Stop it after collecting answers to
reclaim the GPU. Training updates the smaller model's LoRA weights.
Serving needs that student's original weights, tokenizer and adapter.
The same JSONL works with `tune etc/stories.toml` or an external trainer
that accepts these messages and function arguments. TinyStories is useful
for speed and training tests. Check a tool-capable student on complete
tool conversations before serving it.

- Each input line contains one user message with optional system text.
  Functions in `tools` must have distinct names. Use a filename or `-`
  for stdin. Example input is `{"messages":[{"role":"user","content":"Write a haiku."}]}`.
  Supplied assistant history is rejected to keep the labels teacher-generated.
- To teach a repository convention, pass `--teacher-system FILE`. Use a
  nonempty file of at most 65,535 bytes. The collector strips trailing
  line endings and appends the text to any input system message after
  a blank line. The student data keeps the original messages. The
  teacher can still repeat its instructions in the answer, so review
  the labels and keep secrets out of the file.
- The command sends the resulting messages and tool declarations to
  `http://127.0.0.1:PORT/v1/chat/completions` using the requested model,
  temperature zero, no streaming and a per-request token limit (default
  256). A local gateway may forward data to its configured providers.
  Check the destination before sending private prompts.
- Only a complete reply or one valid function selection is accepted.
  The command keeps visible answer text, converts string arguments to
  objects and drops separate reasoning fields. It never executes a tool.
  Function arguments still require review. The command creates a new
  private file only after the whole batch passes validation. A truncated
  answer fails the batch. Increase `-n` and retry. Each training row must
  fit in 65,535 bytes.
- The collector preserves tool declaration order. It writes the top-level
  arguments in declared property order when all fields map uniquely
  and there are at most 32. Extra fields are preserved. This avoids
  training on alphabetized keys when a student follows the declaration.
  The trainer reads existing labels in file order.
- The output has `stop_at_eos = true`. Qwen3 includes the assistant stop
  token in the training targets and omits the template separator after it.
  The separator still appears in history. Existing training files without
  that field retain their original masks and resume fingerprints.

On Thor, Gemma 4 31B supplied the expected names for all 20 C library
questions in the example. With the default split seed, 15 training rows
and five held-out rows, a four-epoch Qwen3 output adapter reduced
held-out loss from 0.0454 to 0.0252 nats per target token. The student
matched all five answers before and after tuning. This checks the
pipeline on a small task where the student already knew the answers.

## Train a Flash GGUF student

Use `tune flash` to adapt a local Flash-family GGUF, for example Falcon-E
1B or BitNet 2B. The [collector](#distill-a-chat-teacher-into-a-smaller-model)
can use any local Chat Completions teacher. Only the reviewed messages and
tool declarations cross between models. The student applies its own chat
template and tokenizer. No teacher weights or tokenizer are needed during
training.

These commands reuse the training and held-out files created above.

```sh
./cfllm pull falcon-e:1b
./cfllm tune flash falcon-e:1b build/student/train.jsonl build/student/falcon.adapter \
  --cpu --threads 8 --epochs 4 --eval build/student/dev.jsonl
./cfllm eval flash falcon-e:1b build/student/dev.jsonl \
  --cpu --threads 8 --adapter build/student/falcon.adapter
./cfllm --cpu --adapter build/student/falcon.adapter chat falcon-e:1b
```

For NVIDIA, replace `--cpu` with `--cuda`. The frozen model computes
hidden vectors and scores on the selected backend. The CPU trains a
rank-eight output projection with AdamW. The trainer caches up to 512 MiB
of frozen features across both splits. Larger splits run in batches of
up to 32 targets and recompute features across epochs. Keep enough memory
for the model, KV cache, scores and optimizer as well.

`eval` reports mean loss per assistant target in nats. An exact turn
requires every target to rank first given the known prefix. Text targets
include the end of the reply. A tool target ends when the guided JSON
object is complete. Compare held-out loss, exact turns and exact call
turns against the unadapted model. Also run the student on new prompts.
A correct tool name without the right arguments will fail an actual task.

To continue training, supply the same base GGUF, examples in the same
order and the original backend. `--epochs` counts additional passes.
A new file stores the adapter and optimizer state. Changing the GGUF
or its tokenizer invalidates the checkpoint.

```sh
./cfllm tune flash falcon-e:1b build/student/train.jsonl build/student/falcon-more.adapter \
  --cpu --threads 8 --epochs 2 --resume build/student/falcon.adapter \
  --eval build/student/dev.jsonl
```

For a tool training example use the reviewed
[coding requests](../tests/data/coding-tools.jsonl). Each assistant call
supplies a single declared function and an argument object. The trainer
checks the target with the same guide used during serving. The trainer
does not run any tools.

```sh
./cfllm tune flash falcon-e:1b tests/data/coding-tools.jsonl build/student/tools.adapter \
  --cpu --threads 8 --epochs 3
./cfllm --cpu --adapter build/student/tools.adapter -p 8184 -j 1 etc/falcon-e-1b.toml
```

On the Jetson AGX Thor CPU, four epochs on the 15 Gemma answers above
reduced held-out loss from 3.49 to 3.26 nats per target token. Falcon-E
1B matched none of the five held-out answers exactly, before or after
training. Qwen3 8B matched all five. Three epochs on the six coding
requests lowered Falcon-E training loss from 0.57 to 0.37, but a live
read request still returned a file range as text. Use a held-out tool
suite to decide whether to switch models.

To test a local Falcon-E 1B file, run `python3 tests/flash-tune.py /path/to/falcon.gguf`.
Add `--cuda` for the NVIDIA path. This exercises training, checkpoint
resume, corruption handling, chat, HTTP and tool targets.

## TinyStories

Use the [TinyStories files](getting-started.md) and a CFabric build.
This small model tests the training loop and adapter lifecycle. The current
trainer accepts a local CPU Stories profile and JSONL chat data.
The base weights stay read-only. Running the same command without the adapter
restores the original behavior.

```sh
printf '%s\n' '{"messages":[{"role":"user","content":"Print four bytes as hex\n"},{"role":"assistant","content":"p8 4"}]}' > build/pair.jsonl
./cfllm tune etc/stories.toml build/pair.jsonl build/demo.adapter --epochs 50
./cfllm --adapter build/demo.adapter -n 8 run etc/stories.toml 'Print four bytes as hex
'
```

The newline is part of the prompt. With the reference checkpoint the
continuation is `p8 4`. This is a memorization test. Use a separate set of
questions to measure transfer. Serve the result with
`./cfllm --adapter build/demo.adapter etc/stories.toml`.
Add `--cuda` or `--hip` to either generation command to apply the trained adapter
on the GPU. Training stays on the CPU. Run `make check-stories-cuda`
or `make check-stories-hip` to compare completions with the expected training targets.

## Data and checkpoints

- Use `-` as the training path to read stdin. Each line must fit in 65,535
  bytes. Use plain user and assistant pairs or the same sequential
  conversations as Qwen3 below. Empty lines are skipped. Overlength
  examples fail with a line number.
- `./cfllm prepare stories train.jsonl` shows every prompt and target as
  a text pair without loading weights or checking token length. For chat
  rows the prompt lists each function name (`F:`), then system
  (`S:`), user (`U:`), assistant (`A:`) and tool (`T:`) lines. It ends at
  the new `A:`. A call target is the assistant text followed on a new line
  by compact JSON with `name` and `arguments`. Only the JSON appears for
  empty text. The next prompt includes the observed result. The tiny
  model uses this compact format for experiments, with only the function
  name from the schema. Serve the exact prompt through `run`. Plain
  two-message text pairs retain their original format.
- Add `--profile etc/stories.toml` after the input filename to check
  token lengths and print JSON counts. This opens the local Stories
  checkpoint and tokenizer and skips all decoder and optimizer steps.
- The user span uses the serving tokenizer, including BOS and its initial
  space. The answer starts a fresh BPE span without either prefix. Only
  answer tokens and EOS contribute to next-token loss. At most 512 input
  positions predict the continuation including EOS.
- Use `--eval held-out.jsonl` for a separate, read-only loss pass. Supply
  your own split. Standard output reports mean cross-entropy in nats per
  target token, counts, epochs and optimizer steps as JSON. Compare
  `initial_eval_loss` at the start of this run with `eval_loss` after fitting.
  `exact_turns` counts whole greedy token matches including EOS. The
  `exact_call_turns` subset includes any text preceding a call. Fields
  prefixed with `eval_` use the separate dataset. Each turn starts from
  reference history. Once a prediction differs the turn is a miss, so
  cached teacher logits suffice to measure exact matches. Use a live
  session to assess alternative wording or recovery after a wrong call.
- `--epochs N` defaults to one. Use `--resume old.adapter` with a **new**
  output path to add epochs, up to 10,000 total. Each run saves once at
  the final epoch and refuses to overwrite a file. The local binary format
  stores both rank-eight matrices, FP32 moments, counters and fingerprints
  for the loaded model, tokenizer and ordered training IDs. Resume checks
  both identities. Inference checks the base. Use the same build and profile.
  This format is private to CFLLM. PEFT export remains planned.

## Implementation and checks

The [C trainer](../src/train/tune.c) runs the frozen decoder once, caching
64 normalized features, 512 base logits, a label and a turn boundary per supervised
position (2,312 bytes before allocation slack). Use small datasets on this
path. The [Chapel operations](../src/train/lora.chpl) add B(Ax) to the
output logits. The embedding table remains frozen. A starts from a fixed
seed and B starts at zero. Update in file order every 32 targets and on
the final partial batch. Clip the mean gradient at norm one, then apply
AdamW with learning rate 0.01, betas 0.9 and 0.999, epsilon 1e-8 and
weight decay 0.01.

Run `make check` for numerical gradient checks and `make check-local`
for adapter replay, byte-identical resume and rejection tests. These CPU
paths use CFabric, C and Chapel. They require no Python training framework,
GPU, downloaded package at runtime or network service.

## Merge chat sources

```sh
./cfllm merge source.jsonl verified.jsonl > build/all.tmp && mv build/all.tmp build/all.jsonl
```

This command uses the Qwen3 conversation reader without loading weights
or a tokenizer. It reads paths in order, accepts stdin as `-`, strips
source metadata, fills missing message fields and sorts tool object keys.
It writes JSONL to stdout and counts to stderr. Keep the temporary file
until the command succeeds. A later error invalidates earlier output.
A single selection label can end with a call. Longer exchanges must finish
with an assistant answer after all observations. Call IDs must be unique
in a conversation. Required arguments are checked for presence and required
strings must be nonempty. This is a sequential chat reader with limited
schema checks. Run `tests/merge.sh` for normalization and rejection tests.

## Split before tokenization

```sh
./cfllm split build/all.jsonl build/train.jsonl build/dev.jsonl --percent 10 --seed 42
```

The default split uses ten percent and seed 42. Inputs are complete chat
rows in the merge format. Both outputs must be new paths. Related rows
stay together, including transitive links through user text, assistant
targets, or a command and its tool-selection equivalent. Multi-step
examples share a key for the ordered function sequence. An individual
intermediate command can occur on both sides. Matching folds ASCII case
and whitespace and discards ASCII punctuation other than underscores in
user text. Non-ASCII bytes are preserved.

The order of group digests determines which groups are held out. Row order
inside each output stays unchanged. Group sizes may prevent the exact
requested proportion. A single connected group fails. The JSON summary
counts groups, conversations and assistant turns. This split measures
validation loss. Reserve separate fixtures and task families for testing
transfer to new problems.

## Prepare Qwen3 chat and tool data

```sh
./cfllm prepare qwen3 "$QWEN3" tests/data/qwen3.jsonl
./cfllm prepare qwen3 "$QWEN3" tests/data/qwen3.jsonl --tokens
./tests/prepare.sh "$QWEN3"
```

Set `QWEN3` to a local directory containing `vocab.json`, `merges.txt`
and `tokenizer_config.json`. This offline command prepares training input
without model weights or PCRE2. The reference is the Qwen3-8B non-thinking
template from local snapshot `ccd10a893cbca613259517c3efe08e151ddf2b8e`.
The [frozen test vectors](../tests/data/qwen3-tokens.jsonl) cover text,
tool selection, a matched observation and an evidence-based answer.

Each assistant turn gets its own sequence. A completed call changes form
when it becomes history, so a single rendering of the entire conversation
would give the wrong generation prefix. By default stdout reports the
number of input rows, assistant turns, total input tokens including repeated
history, supervised tokens and longest sequence. With `--tokens` it emits
one JSON object per turn. `line` and `turn` start at 1. `target_start` is
the zero-based index of the first supervised ID in `input_ids`. Predict
ID i from position i-1 for i from that index through the final ID. Earlier
assistant replies, user input, tool outputs and the empty thinking prefix
are context only. Keep all turns of a row in the same split.

Supported input is text JSONL with an optional initial system message,
alternating user and assistant messages and optional `tools` with
distinct function names. Each assistant turn can select one function
with object arguments. Use string content and match the result's
`tool_call_id` before continuing. A selection example may end at its call.
Keep lines below 65,536 bytes and each rendered sequence within 40,960
tokens. The native splitter handles ASCII, Latin letters through U+02AF,
basic CJK ideographs and selected punctuation and symbol blocks. Other
characters fail preparation. Treat a nonzero exit as invalidating the
entire stream. Use a temporary file before publishing tokenized output.

Use the same JSONL input for [Qwen3 training](#tune-qwen3-query-and-value-projections).
The trainer prepares the token IDs and loss boundaries internally.

## Inspect the Qwen3 reference checkpoint

```sh
./cfllm inspect qwen3 "$QWEN3"
./tests/qwen3-load.sh "$QWEN3"
```

This profile accepts the local two-shard Qwen3-8B ModelOpt NVFP4 export.
The loader checks the architecture, index, 1,227 named views, shapes,
dtypes, offsets and scalar factors. Keep both mappings alive for every
consumer of a borrowed view. Packed projection rows contain two E2M1
weights per byte, low nibble first, with one E4M3 scale per 16 weights
and a global FP32 factor. Embeddings, affine parameters and the separate
output head are BF16. Inspection validates metadata and scalar factors.
It does not scan every weight for exceptional values.

Use `cfllm prepare qwen3 "$QWEN3" prompts.jsonl --prompt` for inference
requests ending in a user or matching tool message. Each line yields
one `input_ids` array. The chat formatter and non-thinking generation
prefix are shared with training. The prompt path rejects completed
assistant answers and calls still awaiting an observation.

## Learn from completed server replies

A small CPU proposer can remember useful continuations across requests.
The target model still evaluates every proposed position. A successful
batch shares weight reads among multiple positions. If the target
disagrees, it supplies the correction and discards the rest of the draft.
The proposer never executes a function or changes the checkpoint.

Start one private server per trusted session. Pick one of these examples.

```sh
./cfllm --cuda --learn etc/gemma4.toml
./cfllm --cpu --learn etc/sophon-flash.toml
./cfllm --cuda --learn etc/gpu/gptoss.toml
./cfllm --cuda --learn --tensor-cores etc/gpu/qwen4.toml
```

Set `learn = true` in the matching model table to enable it by default.
Use `--no-learn` to disable it for one launch. Each worker has its own
memory. With several workers a new request may reach a different one.
The prompt and response IDs can encode private data, including function
arguments. Keep learning off on a shared endpoint.

| TOML table | Local learning support |
|---|---|
| `[gemma4]` | [Gemma 4](gemma-specialization.md#learn-draft-continuations-during-inference), with optional read-only JSONL seeds and a private replay file |
| `[qwen3]` | Qwen3 NVFP4, with optional read-only JSONL seeds and a LoRA adapter |
| `[snapshot]` | Qwen4 CUDA server with MTP and DFlash2 off |
| `[gptoss]` | Native GPT-OSS CUDA or HIP server |
| `[flash]` | Text requests with a four-position verifier on CPU or GPU |

Any of these workers can start with `--learn-from FILE` or
`learn_from = "path/to/answers.jsonl"` in the same TOML table.
Qwen4, GPT-OSS and Flash support imports in server mode only. Qwen4
uses its non-thinking template for text and tool calls. GPT-OSS and
Flash accept text-only examples because their gateway formats tool
requests separately. Use the final channel for GPT-OSS and non-thinking
text mode for Flash. The servers reject invalid files at startup.
Live replies stay in memory unless you opt into a Gemma replay file.

Use greedy decoding without a schema guide. A sampling request can still use ordinary prompt lookup.
Incomplete replies and failed writes do not train these workers.
`CFLLM_DRAFT_TRACE=1` prints proposal counts and sources. To disable
both learned and prompt speculation use `CFLLM_NO_DRAFT=1`.

Measure elapsed time for complete replies and compare the actual
function names and arguments. Caching a prompt can already speed up
a repeat with learning off. A novel task may have no matches and
still costs a full target decode.

### Measure new tool arguments

Start a fresh single worker, then run [the checked loopback
test](../tests/tool-speed.py) in a second terminal. Repeat with
`--no-learn` in place of `--learn`. The client checks every function and
parsed argument without executing any tools.

| Start the worker | Run the client |
|---|---|
| `./cfllm --cuda --no-mtp -c 2048 --learn etc/gemma4.toml` | `python3 tests/tool-speed.py` |
| `./cfllm --cuda --tensor-cores --learn etc/gpu/qwen3.toml` | `python3 tests/tool-speed.py --weather -p 8183` |

These Thor runs used greedy generation. Paris and Osaka were the first
two examples. The next 13 cities were all different. The table counts
all completion tokens divided by total wall time on those 13 requests.
The client checks two additional calls separately, including a change
to the city, duration and units in the forecast case.

| Model and task | Learning | First two calls | Next 13 calls | Tokens/s on next 13 |
|---|---|---:|---:|---:|
| Gemma 4 31B, three arguments | Off | 10.03 s | 55.78 s | 6.29 |
| Gemma 4 31B, three arguments | Online | 7.84 s | 6.07 s | 57.83 |
| Gemma 4 31B, three arguments | Two Gemma examples, read-only | 2.51 s | 6.07 s | 57.86 |
| Compact Gemma 4, three arguments | Off | 8.66 s | 47.73 s | 7.35 |
| Compact Gemma 4, three arguments | Two Gemma examples, read-only | 2.14 s | 5.20 s | 67.44 |
| Qwen3 8B, three arguments | Off | 6.83 s | 29.93 s | 15.00 |
| Qwen3 8B, three arguments | Online | 5.21 s | 5.33 s | 84.31 |
| Qwen3 8B, three arguments | Two Gemma examples, read-only | 2.66 s | 5.29 s | 84.84 |
| Qwen3 8B, three arguments | Same examples and a Q/V adapter | 2.10 s | 5.36 s | 83.79 |
| Qwen4 35B-A3B, three arguments | Off | 5.89 s | 25.52 s | 27.43 |
| Qwen4 35B-A3B, three arguments | Online | 4.80 s | 11.74 s | 59.62 |
| Qwen4 35B-A3B, three arguments | Two Gemma examples, read-only | 5.41 s | 10.68 s | 65.57 |
| Qwen3 8B, one argument | Off | 4.92 s | 18.86 s | 12.78 |
| Qwen3 8B, one argument | Online | 4.24 s | 2.81 s | 85.89 |
| Qwen3 8B, one argument | Nine Gemma examples, read-only | 2.59 s | 2.83 s | 85.03 |

The first pair includes cold inference after the server starts listening.
The three-argument runs used the forecast client without `--weather`.
The Qwen runs used CUDA Tensor Cores. The Q/V adapter used two layers
and rank four, trained for one epoch on the same pair. Adapter loading
precedes the timer. All 17 calls already had the right arguments on
the base models. The adapter run checks that verification still works
with changed weights.
For the read-only runs we collected Paris and Osaka from the full
Gemma teacher, stopped the teacher, then served each model with those
two examples. The compact checkpoint used 16,128 feed-forward channels.
The one-argument read-only run used nine other cities. Each model has a
different tokenizer and tool format. Compare rows within a task.
The speedup depends on a repeated template and correct guesses. For open
text and new tools, measure cold requests and ordinary decode separately.

## Local Qwen3-8B inference

```sh
./cfllm run qwen3 "$QWEN3" --threads 12 -n 16 'What is 2+2? Answer with one digit.'
./cfllm run qwen3 "$QWEN3" --threads 12 -n 96 --chat request.json
make check-qwen3 QWEN3_DIR="$QWEN3"
```

The CLI defaults to greedy CPU inference with FP32 activations and KV storage. It
decodes packed weights on demand. The optional activation and KV
quantizers are bypassed. Use 1 to 16 lanes (default 8), up to 40,960
positions and an explicit token budget when possible. Each cached
position uses 288 KiB. Pass `--cuda` or `--hip` for GPU projections with
either output or query/value adapters. To serve OpenAI chat requests
and [tool calls](gpu.md#tool-calls), start `./cfllm etc/gpu/qwen3.toml`.
The HTTP server uses a single worker and reuses matching KV prefixes.

For batched CUDA inference, add `--tensor-cores` or set
`tensor_cores = true` in `[qwen3]`. Use `--no-tensor-cores` to override
the profile. This is opt-in. The kernel splits FP32 activations into
a leading part and a rounding residual, both FP16 for NVFP4 projections
and both BF16 for the output head. It accumulates both products in
FP32. Rounding and summation order can change a close token choice.
One to three input rows still use the original FP32 projections.

This option also splits Qwen3 inference attention across the visible
prefix when it exceeds 256 tokens and fits the CUDA KV mirror. Each
position uses the same range boundaries in a prompt, a draft tile and
a single decode step. The split uses the existing 32 MiB staging
buffer. Its FP32 summation order differs from `--no-tensor-cores`.
Training and `eval` retain their original attention order so existing
optimizer checkpoints and cached features remain compatible.

```sh
./cfllm --cuda --tensor-cores --learn etc/gpu/qwen3.toml
python3 tests/q3learn.py "$QWEN3" --cuda --tensor-cores
```

By default the last argument is a user message. Use `--raw TEXT` for a
plain continuation. Use `--chat FILE` for one compact JSON request with
`messages` and optional `tools`, or `--chat -` for stdin. Chat mode
requires a complete response including the stop token. It returns an
assistant message with at most one structured call. The caller must
validate every action, handle tool execution, then append both the
assistant message and the matching result before the next request.

For a bot, keep a single process open per session with
`./cfllm run qwen3 "$QWEN3" --threads 12 --chat-stream -`. Send a full
request on each line and flush stdin. Read one complete assistant JSON
line before sending the next request. Close stdin at the end. You can
also pass a JSONL filename. Every line defines its own history. CFLLM
loads the checkpoint and optional adapter once, reusing KV rows only for
the exact shared token prefix. The stream reserves address space for
40,960 positions. Invalid input or an incomplete generation ends the
process with a nonzero status. No partial reply is emitted for that turn.

### Learn verified Qwen3 drafts in memory

```sh
./cfllm --learn etc/gpu/qwen3.toml
# Or keep one CPU process open for a stream of JSONL requests
./cfllm --cpu --learn run qwen3 "$QWEN3" --chat-stream -
```

Set `learn = true` in `[qwen3]` for the same behavior. Learning defaults
to off. `--no-learn` overrides TOML. Both the CLI stream and the single
HTTP worker can learn repeated continuations, including tool call syntax.
A process starts empty unless seeded. Binary replay and `CFLLM_G4_LEARN` apply
only to [Gemma](gemma-specialization.md#learn-draft-continuations-during-inference).

The worker remembers up to 64 completed greedy responses. Each record
holds the last 128 prompt tokens and the start of the response, up to 512
tokens total. This memory can contain private text and tool arguments
across requests. Use one process per trusted session. Stochastic sampling
and constrained generation skip learning. Failed or truncated replies
are discarded. Set `CFLLM_DRAFT_TRACE=1` to see proposal and match counts
with `source=learned` or `source=prompt`.

A learned draft can occupy up to 31 of 32 rows in a single forward pass.
The last prompt tile can also verify guesses alongside the new prompt
tokens. Qwen3, Gemma and Qwen4 can also copy up to three changed values
into a new tool call. Two distinct examples must agree on the candidate.
The learner looks for spans of 1–8 tokens, at least two unchanged tokens
between spans and eight matching tokens on either side of the edited
region. Each old value must occur once, without overlap. Re-encoding
under the model's tokenizer allows a different token count or ASCII
lowercasing, such as `Celsius` to `celsius`. Ambiguity disables the
shortcut. Up to 128 tokens can be proposed over several passes.

Use whole-response latency when comparing these runs. HTTP decode
statistics exclude tokens verified during prefill.

The model checks each draft and can replace a guessed city, function
name or any other token. Its weights stay frozen. Use
[distillation](#distill-a-chat-teacher-into-a-smaller-model) to train a
separate student that can run after shutting down the teacher.

Run `python3 tests/q3learn.py "$QWEN3"` to compare five tool calls
with and without learning. Add `--cuda` for NVIDIA. In one eight-thread
CPU run on Thor, the four requests after the initial Paris example took
40.0 seconds with learning off and 14.3 seconds with it on. The two
requests for new cities took 21.3 and 9.1 seconds respectively. All five
outputs matched byte for byte. These are elapsed times on a shared host
for a repetitive tool task. A new task may have no useful drafts.

### Start with reviewed teacher examples

Use the [distillation](#distill-a-chat-teacher-into-a-smaller-model)
training split to propose drafts on the very first request. Keep the
development split separate. You can stop the teacher before starting
the student.

```sh
./cfllm --cpu --learn-from build/student/train.jsonl run qwen3 "$QWEN3" --chat-stream -
# Or combine seed examples with live learning in one HTTP worker
./cfllm --learn-from build/student/train.jsonl --learn etc/gpu/qwen3.toml
```

For a repeatable tool test, run the full Gemma teacher on port 8181
and collect two forecast calls. Use a new output file for each run.

```sh
umask 077
mkdir -p build/student
python3 tests/tool-speed.py --prompts | ./cfllm distill gemma4:31b - build/student/forecast.jsonl -n 72
```

Review the two answers and stop the teacher. Pick one server below.
Run `python3 tests/tool-speed.py -p PORT` in a second terminal, using
8181 for the full model, 8182 for an existing [compact
checkpoint](gemma-specialization.md), 8183 for Qwen3 or 9999 for Qwen4.

```sh
./cfllm --cuda --no-mtp -c 2048 --learn-from build/student/forecast.jsonl etc/gemma4.toml
./cfllm --cuda --no-mtp -c 2048 --learn-from build/student/forecast.jsonl etc/gemma4-code.toml
./cfllm --cuda --tensor-cores --learn-from build/student/forecast.jsonl etc/gpu/qwen3.toml
./cfllm --cuda --tensor-cores -c 2048 --learn-from build/student/forecast.jsonl etc/gpu/qwen4.toml
```

Set `learn_from = "../../build/student/train.jsonl"` in the existing
`[qwen3]` table of `etc/gpu/qwen3.toml` for the same import. Relative
TOML paths start at the profile directory. A CLI filename takes priority.
`--no-learn` skips both the configured import and live learning.

The worker reads training JSONL once at startup and tokenizes each
assistant turn with the student's chat template. For Qwen3 drafts,
top-level arguments follow the tool's declared property order if each
argument maps uniquely and there are at most 32. This leaves the labels
used by the trainer intact. The worker retains the last 64
turns in the same bounded memory described above. Import alone keeps this
memory fixed. With `learn = true` or `--learn`, successful live replies
gradually replace the imported examples. Neither mode writes the file.
The student checks every guess with its own weights and any loaded LoRA
adapter. Only `tune` changes the adapter.

In a Thor CPU run with eight threads, seeding Qwen3-8B with nine Gemma 4
31B weather examples reduced the elapsed time for three held-out requests
from 75.5 to 37.0 seconds including startup. The generated tool calls for
Paris, Osaka and Cairo were byte-identical to the unseeded run. This small
test measures shared tool syntax. The same three calls were already
correct before training a four-epoch output adapter and stayed correct
after training. `tests/q3learn.py` also checks that a Lisbon example
leaves the first live Paris request correct.

## Tune Qwen3 query and value projections

Use the local two-shard Qwen3-8B ModelOpt NVFP4 directory as `QWEN3`.
Start with a short conversation and a small number of layers. CPU training
through the full decoder can take a long time. Use fresh output filenames.

```sh
./cfllm prepare qwen3 "$QWEN3" train.jsonl
./cfllm tune qwen3 "$QWEN3" train.jsonl build/qv.adapter \
  --lora qv --layers 2 --rank 8 --alpha 16 --lr 0.0005 \
  --accum 3 --epochs 2 --threads 12 --eval dev.jsonl
./cfllm eval qwen3 "$QWEN3" dev.jsonl --adapter build/qv.adapter --threads 12
./cfllm run qwen3 "$QWEN3" --adapter build/qv.adapter --threads 12 --chat prompt.json
./cfllm tune qwen3 "$QWEN3" train.jsonl build/continued.adapter \
  --resume build/qv.adapter --epochs 1 --threads 12
```

Select `--lora qv` for attention adapters. A fresh run without this flag
keeps the existing head trainer. Resume and inference detect the saved
format. The `--chat-stream -` protocol works with either format.

For CUDA, add `--cuda` to both training and evaluation. The following
example trains two layers with split-input Tensor Cores. Resume with
the same device and Tensor Core setting. Either CPU or GPU can serve
the resulting adapter.

```sh
./cfllm tune qwen3 "$QWEN3" train.jsonl build/qv-cuda.adapter \
  --lora qv --layers 2 --rank 4 --alpha 8 --accum 2 --threads 8 \
  --cuda --tensor-cores --eval dev.jsonl
./cfllm eval qwen3 "$QWEN3" dev.jsonl --adapter build/qv-cuda.adapter --cuda --tensor-cores
./cfllm --cuda --tensor-cores --adapter build/qv-cuda.adapter --learn-from train.jsonl etc/gpu/qwen3.toml
```

The GPU runs the matrix projections, including transposed BF16 and
NVFP4 products for gradients when weights are resident. These products
read the original packed weights. The unused weight upload buffer holds
the full vocabulary for up to 32 token positions on both passes. Staged
weights use CPU gradients. Adapted blocks use the same host attention,
normalization and activation functions on both passes. CPU workers
compute independent vocabulary losses and SwiGLU rows in parallel.
The trainer sums losses in token order and updates the LoRA factors
on the CPU.

### Reuse frozen inputs across Q/V runs

When training the last few layers, add `--prefix-cache FILE` to skip
the frozen part of the decoder on subsequent runs. The first run
creates a private file. Later runs read it without modifying it.
Omit the option for the default in-memory behavior.

```sh
for rank in 4 8; do
    ./cfllm tune qwen3 "$QWEN3" train.jsonl "build/qv-rank-$rank.adapter" \
        --lora qv --layers 2 --rank "$rank" --alpha 8 --accum 2 --threads 8 \
        --cuda --tensor-cores --eval dev.jsonl --prefix-cache build/qv.prefix
done
```

A fresh trial can change rank, alpha, learning rate, accumulation or
epoch count. Resume still uses the saved adapter settings. Keep the same
base model, tokenizer, training and evaluation tokens, label boundaries,
layer count and compute mode. Changing the GPU attention limit can also
invalidate the file. A mismatch or a failed checksum stops training
before an update. Choose a new path when changing the inputs.

Use trusted files from the same build and machine. Treat the derived
activations as private training data. The file stores only the FP32
residuals that fit the in-memory cache, up to 512 MiB per dataset plus
a header and checksum. Uncached turns are recomputed. The option
requires at least one frozen layer and one cacheable turn.

### Measure Q/V training time

Run the [benchmark](../tools/bench-q3-training.sh) from the repository root
with `jq` and GNU `/usr/bin/time`. The optional last argument is a previous
executable. The script checks its CUDA checkpoint and JSON report against
the new CUDA run byte for byte.

```sh
tools/bench-q3-training.sh "$QWEN3"
tools/bench-q3-training.sh --reuse "$QWEN3"
tools/bench-q3-training.sh "$QWEN3" ./cfllm ./build/cfllm-before
```

The benchmark uses two forecast calls for training and one for evaluation,
with arguments in schema order. It times the whole command, including model
verification, one rank-four update across two layers, held-out scoring and
saving the adapter. There are 71 training targets and 37 evaluation targets.

Use `--reuse` to time cache creation and a second run with the saved
inputs. The script creates separate temporary CPU and GPU caches and
compares the two adapters and reports within each backend. One Thor run
with other GPU work in progress gave the following wall times.

| Backend | Create cache | Reuse cache | Speedup |
| --- | ---: | ---: | ---: |
| CPU, eight threads | 56.50 s | 12.47 s | 4.53× |
| CUDA with Tensor Cores | 8.48 s | 4.74 s | 1.79× |

These ratios apply to repeated trials on the same examples. The earlier
benchmark without a disk cache on Thor took 60.20 and 87.01 seconds on CPU.
With `--cuda --tensor-cores` and no other GPU processes detected, the same
training command took 5.69 seconds, 10.6× faster than the quicker CPU run.
The executable from `2f14823` took 8.27 seconds on CUDA immediately after
that run. The changes reduced CUDA wall time by 31% with an identical
checkpoint and report.

GPU contention matters. Nine runs of the updated executable that overlapped
other GPU jobs ranged from 6.12 to 16.67 seconds, with a median of 8.72.
These timings cover a short run with shared prompts. Longer training
jobs spend a different fraction of time loading weights and evaluating.

The base model already predicts these labels almost perfectly. Use this
fixture to measure time and check reproducibility. For a test with a
measurable loss change and deterministic resume, run
`python3 tests/q3tune-cuda.py "$QWEN3"`.

An earlier Thor run with alphabetized teacher answers took 90.4 seconds
on CPU, 18.9 seconds with `--cuda` and 11.2 seconds with both CUDA flags.
Argument order alone changed the held-out exact-token score from one to
zero even though the function and values were correct. Check parsed
arguments and task completion on your own held-out examples.

### Q/V options and memory

| Q/V option | Default | Meaning |
| --- | ---: | --- |
| `--prefix-cache FILE` | Off | Reuse frozen inputs across runs with the same data and layer boundary |
| `--layers` | 36 | Number of consecutive blocks at the end of the decoder, from 1 to 36 |
| `--rank` | 8 | Rank of each independent query and value update, from 1 to 128 |
| `--alpha` | rank | Positive numerator of the LoRA scale, at most 65,536 |
| `--lr` | 0.0002 | Constant AdamW learning rate, greater than zero and at most one |
| `--accum` | 1 | Assistant turns per optimizer step, from 1 to 65,536 |

Each adapted projection adds `(alpha/rank) B(Ax)` to its frozen output.
For queries this happens before head normalization and rotary embedding.
For values the adapted rows enter the KV cache. The frozen projection
weights are decoded directly from packed rows. No dense weight delta is
materialized. A starts from a uniform distribution with seed 42, B at
zero. The initial logits therefore match the base.

The [trainer](../src/train/q3lora.c) processes whole assistant turns in
file order. Loss includes the response and its turn ending. Masked prompt
and tool tokens can still influence later predictions through attention.
An update divides the accumulated gradient by the actual number of
supervised tokens, clips its global norm at one and applies FP32 AdamW
with betas 0.9 and 0.999, epsilon 1e-8 and weight decay 0.01. The final
partial batch is flushed at each epoch boundary. `--eval` is read-only.
Standalone evaluation runs the base and adapter on the same histories.

The [decoder](../src/models/q3decode.c) checkpoints one 4,096-element
residual per input position per adapted block. When a turn has frozen
inputs, the decoder can reuse up to 64 MiB of its idle KV allocation for
raw queries and keys, pre-FFN residuals and SwiGLU inputs. It recomputes
tiles that do not fit. It traverses tiles in reverse so
later queries contribute to gradients of earlier keys and values. In
the last block, a tile with no supervised predictions needs only keys
and values. The trainer skips its queries and feed-forward network
while retaining the value adapter and both attention gradients. The
attention score scratch grows linearly with context. Training memory
includes the following allocations in addition to the base model.

- FP32 parameters, gradients and both AdamW moments use 16 bytes per
  trainable parameter. There are `13,312 × rank × layers` parameters.
  At rank eight across all layers this is 3,833,856 parameters and
  58.5 MiB for those four arrays.
- Per sequence position, KV uses 288 KiB, saved residuals use 16 KiB
  per adapted layer and gradient storage uses another 24 KiB. At full
  depth this totals 888 KiB per position before tile scratch. The
  training sequence has one position fewer than the rendered token count.
- With fewer than 36 adapted layers, the trainer caches up to
  512 MiB of residuals per dataset at the input to the first adapted block.
  While building this cache, consecutive turns reuse the frozen layers'
  KV and residuals up to the first differing token ID. The first held-out
  turn may reuse matching full tiles from the first cached training turn
  that survived every rewind. This preserves standalone evaluation tile
  boundaries. Token IDs remain resident. Turns that do not fit are
  recomputed on each pass.
  No activation from an adapted block is reused after an update.

The local `CFQ3QVA1` checkpoint stores Q then V in ascending layer order.
Each pair contains FP32 A[rank,4096] and B[output,rank] in row-major order,
with output widths 4,096 and 1,024 respectively. The file includes both
moment arrays, optimizer step, completed epochs, hyperparameters, base
and data fingerprints and a corruption checksum. Use trusted files from
the same build and ABI. Resume requires the original training IDs and loss
boundaries. It inherits the saved options and rejects changes. The epoch
count on resume is additional. The base checkpoint remains read-only.

```sh
make check
make check-qwen3-grad QWEN3_DIR="$QWEN3"
make check-qwen3-lora QWEN3_DIR="$QWEN3"
```

The numerical test compares gradients of both factors with central
differences across two blocks and a tile boundary. The CLI test checks
resumed checkpoint bytes, loss, domain checks and loading for inference.
These checks use local weights and require no Python training framework.

## Tune a Qwen3 output adapter

```sh
./cfllm tune qwen3 "$QWEN3" train.jsonl build/q3.adapter --eval dev.jsonl --epochs 8 --threads 12
./cfllm eval qwen3 "$QWEN3" dev.jsonl --adapter build/q3.adapter --threads 12
./cfllm run qwen3 "$QWEN3" --adapter build/q3.adapter --threads 12 --chat prompt.json
./cfllm tune qwen3 "$QWEN3" train.jsonl build/more.adapter --resume build/q3.adapter --epochs 2
make check-qwen3-tune QWEN3_DIR="$QWEN3"
```

The output adapter trainer freezes the entire decoder. It learns a rank-eight
FP32 update B(Ax) on the separate output head. It leaves attention and
MLP projections frozen. Use it for small supervised experiments. Start
with one verified conversation, then compare against a separate set of
development tasks. Token loss, exact greedy turns and actual completion of
multi-step tasks answer different questions.

CPU is the default. Add `--cuda` to `tune qwen3` or `eval qwen3` for
the output adapter to run the frozen projections, feed-forward layers
and supported attention on the GPU. The CPU still computes the LoRA
updates. Add `--cuda --tensor-cores` to use the same split inputs as
[batched inference](#local-qwen3-8b-inference). Resume with the same
backend and Tensor Core setting as the original training run. Floating
point results can vary slightly across backends. You can serve either
adapter on CPU or GPU.

For a real-weight check of CPU and CUDA scores and deterministic resume
with both adapter types, run `python3 tests/q3tune-cuda.py "$QWEN3"`.

Use `eval` to score a saved adapter against the base on any compatible
JSONL file, or supply `-` to read stdin. Omit `--adapter` for the base
alone. Both scores use the same frozen features and reference history.
The command writes a single JSON record without changing the model or
checkpoint. Loss is mean cross-entropy in nats per target token.
`exact_call_turns` counts whole assistant turns that match greedily,
including any text before the call. A different explanation can lower
this score even when the command matches. Check actual tool use in a
live session as well.

- Each assistant turn reuses only the common token prefix of the last KV
  cache. Short examples share a tile of up to 32 decoder rows. Attention
  and rotary positions rewind at each branch so a turn cannot attend to
  the discarded suffix of a previous example. This reduces repeated
  weight reads without changing the order of supervised tokens.
  The normalized hidden row at position i predicts token i+1.
  Only target rows are retained. The complete vocabulary contributes to
  cross-entropy, including the end-of-turn and, by default, the following
  newline. Distilled rows stop at the end-of-turn token.
- Features cost 16 KiB per target plus labels and allocation slack. The
  first 64 batches per dataset also cache up to 2,048 frozen logit rows
  (about 1.16 GiB). Further batches recompute the head for each pass.
  KV storage reserves address space for the profile maximum. The CPU
  touches the pages for the exercised prefix. Use a smaller input to
  limit the cost of initial feature extraction.
- B starts at zero. A uses a fixed seed of 42. Apply AdamW in dataset
  order with 32 target tokens per step, including the final partial batch,
  learning rate 0.001, betas 0.9 and 0.999, epsilon 1e-8, weight decay
  0.01 and mean gradient clipping at norm one.
  Workers score independent target rows in parallel. The rank-eight
  Chapel kernels split gradient accumulation by parameter range and
  preserve token order within each range. AdamW updates disjoint ranges
  after computing one clipping factor for the batch. Increasing
  `--threads` also speeds up repeated epochs on cached features.
- `--eval` supplies separate conversations. The user owns the split.
  `--resume` adds epochs. Use a fresh output filename every time.
  The private `CFQ3OUT1` file holds parameters, FP32 moments and counters.
  Local fingerprints cover the model shards, tokenizer inputs, ordered
  token IDs and loss boundaries. Inference checks the base and file
  checksum. Resume also checks the training stream and step count. The
  format is for the same build and host ABI. It has no authenticity
  guarantee. Use trusted local files.
