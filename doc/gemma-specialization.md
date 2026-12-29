# Workload-specific Gemma inference

| Goal | Workflow | Check before rollout |
|---|---|---|
| Speed up repeated tasks with the same weights | [Learn draft continuations](#learn-draft-continuations-during-inference) → [diagnose speculation](#diagnose-speculation) | Check complete replies on new arguments. Keep replay data private. |
| Reduce weight traffic | [Collect activity](#collect-calibration-activity) → [build a smaller GGUF](#build-and-run-a-smaller-gguf) → [evaluate](#rebuild-and-evaluate-as-activity-changes) | Grade held-out tasks. [Thor results](#thor-experiment-december-29-2026) show how pruning can break JSON. |
| Serve a tested candidate | [Route with `auto`](#route-requests-with-the-auto-model) or [automate distillation and serving](#automate-distillation-and-serving) | Keep the parent on its own port and test fallback before switching traffic. |

## Goal and constraints

Track correctness, time to first token, decode tokens per second, memory,
bytes read and fallback frequency. A faster wrong answer fails. Keep
the original file and profile separate. Route traffic to a candidate
only after an explicit choice.

For the pinned Gemma 4 31B Q4_K_M, the matrices read by a dense forward pass
including the tied head total 18,302,570,496 bytes. The entire tensor payload
is 18,307,899,264 bytes. Even removing all alignment gaps could save little.
At [Thor's 273 GB/s peak](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/),
50 single-stream tokens/s would allow 5.46 GB per token, before KV reads and
other work. A physical reduction, multiple accepted tokens per pass, or
a smaller backend for some requests can address that gap.

## Experiments and rollout

1. Optimize the dense CUDA kernels while comparing every tested output with
   the existing FP32 projection. Repeat warmed HTTP requests in alternating
   order on the same host. Count generated tokens after the prompt separately.
2. Convert the 55 Q6_K tensors to Q4_K and measure the result. Keep the full
   tokenizer and head. Check a two-turn tool call with a fixed result.
3. Collect aggregate activity after GeGLU for each layer and channel during
   normal inference. Count token occurrences independently. Persist totals
   between runs, without prompt text or ordered token sequences. Treat even
   aggregate profiles as private and keep one per parent and workload.
4. Rank channels on calibration traffic. Physically gather matching gate and
   up rows and down columns. Compare selecting entire K blocks with selecting
   individual channels and re-encoding down rows. Preserve attention and the
   vocabulary, since a rare identifier can be essential in a tool argument.
   Evaluate multiple widths, including an unpruned control. This is a
   data-dependent pruning heuristic. The optional distillation stage below
   then fits the surviving post-FFN normalization weights.
5. Serve separate candidates on separate ports. Give callers stable aliases
   and an explicit parent route. Select eligible providers before streaming,
   record latency and errors, and fail over only before delivering output.
   Pin tools and out-of-scope requests to backends tested for those cases.
6. Refit on fresh calibration traffic and replay separate held-out requests.
   Record expected outputs or executable checks, schema validity, failed
   attempts and absolute latency. Compare answers against independent checks
   before enabling a candidate. Keep a rollback path. Evaluate using a small
   candidate for verified proposals if it cannot reliably answer on its own.

## Reference implementations

The requested `../../vllmthor` tree was absent here. The local Thor experiments
are under `../../vllmqwen` at revision `f289bb3`. In `light/`,
`experiments/profile_expert_visits.py` measures ordered projection visits,
`experiments/build_code_vocab.py` separates fit data from held-out sources,
and `verified_vocab.py` restricts the draft head. `adaptive.py` checks proposed
tokens with the full model. `learn/router.py` limits specialists to eligible
requests and `learn/train.py` fits adapters from reviewed examples. Those
are distinct stages. A high token frequency by itself cannot justify
discarding part of the full model's output vocabulary.

Related approaches include [structured pruning](https://arxiv.org/abs/2305.11627),
[activation-based importance](https://arxiv.org/abs/2312.11983),
[verified speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html)
and [preference-based routing](https://arxiv.org/abs/2406.18665).

## Collect calibration activity

```sh
CFLLM_G4_PROFILE=build/coding.stats ./cfllm --cuda etc/gemma4.toml
# In another terminal, after representative requests
./cfllm inspect build/coding.stats --keep 0.75
```

The same environment variable works with `run` and `--chat-stream`.
Use a separate file per workload. The writer takes a lock, resumes a
matching profile and atomically replaces the snapshot after each request.
A size check and a SHA-256 digest of 1,024 sampled pages detect accidental
checkpoint mix-ups. Use a full file digest for integrity checks.

Each evaluated input row contributes one token count and the squared
GeGLU value of each channel, including verification rows. Cached prefix
rows contribute only when recomputed. The CUDA accumulator stays on the
device until a request finishes. Profiling adds work and about 7 MB of disk
writes per request. Leave the variable unset for production benchmarks.
Protect the profile as workload data. Rare token counts can be identifying.
Retained activity is a calibration statistic and cannot establish accuracy.

## Build and run a smaller GGUF

```sh
./cfllm compact gemma4:31b build/coding.stats build/models/gemma4-code-16128.gguf 16128
./cfllm --cuda -n 64 run build/models/gemma4-code-16128.gguf 'Write a C function to reverse a list.'
python3 tests/gemma4-tools.py cli build/models/gemma4-code-16128.gguf
```

The last number is the new feed-forward width. Choose a positive multiple
of 256 below the parent's width. 16,128 keeps 75% of the original 21,504
channels in each of 60 layers. Selection is independent for each layer.
The default `channels` mode copies gate and up rows, gathers the matching
down columns and re-encodes each down row in its original Q4_K or Q6_K
format. Append `blocks` to select whole groups of 256 channels and copy
the down blocks without any additional quantization error. Both modes are
lossy because they drop channels. Both preserve the full output vocabulary.

The builder reads a complete snapshot while the parent can continue
collecting activity. Use a fresh output name for every revision. Only
deploy after the command exits successfully and held-out checks pass.
Subsequent builds from the full model can bring back previously dropped
channels. A profile collected from a subset is specific to that subset.

## Route requests with the auto model

Run each command in its own terminal. The parent and compact server each
allocate a KV cache. The router itself needs libcurl and no GPU.

```sh
./cfllm etc/gemma4.toml
./cfllm etc/gemma4-code.toml
./cfllm etc/auto.toml
```

Connect a client to `http://127.0.0.1:8180/v1`. Send `model: "auto"` or
omit the model for routing. Pin `full` or `code` to test one backend
directly. A pinned call never fails over. The `X-CFLLM-Backend` response
header identifies the selected alias. The response body retains the
provider's model ID. Check available aliases at `GET /v1/models` and
per-backend counters at `GET /v1/router/stats`.

```sh
curl -sSi http://127.0.0.1:8180/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Copy the following verbatim. The sum is 42."}],"max_tokens":64}'
```

In [the example](../etc/auto.toml), only short text requests containing
`verbatim` in the last user message are eligible for the compact model.
Tools, longer inputs and other requests go to `full`. This is an example
policy. Choose rules from your own held-out evaluation. To balance two
replicas, give both the same eligibility rules and leave `fallback` off.

Each `[[router.backends]]` table needs a unique `name`, the provider's
`model` ID, and the API base `url` ending before `/chat/completions` or
`/systemone`.
Use HTTPS for remote providers. Local HTTP workers use
`http://127.0.0.1:PORT/v1` or `http://localhost:PORT/v1`. Set `key_env`
to the name of an environment variable holding the provider's bearer
token. The router never forwards incoming credentials or follows redirects.
Requests, including tool arguments, can reach every configured eligible
provider on retry. Only configure providers allowed to receive that data.

Choose how [System One](api.md#system-one-decisions) requests reach each backend.

| `systemone` setting | Chat | Explicit decision alias | Automatic decisions |
|---|---|---|---|
| Omitted | Yes | Try `/systemone`, then adapt chat if unsupported | No |
| `false` | Yes | No | No |
| `true` | No | Use `/systemone` | Yes |
| `"chat"` | Yes | Adapt `/chat/completions` | Yes |

The router checks each requested answer before delivering a successful
response. Missing answers, unknown choices and out-of-range numbers can
trigger fallback to another eligible decision backend. Chat filters
(`match`, `tools`, `drop_effort`) apply to chat requests only. A dedicated
decision backend rejects these configuration keys.

- `max_bytes` bounds the original request body for automatic selection.
  `match` requires a case-sensitive substring in the last user's text.
  `tools = true` permits tool declarations and tool history. Direct aliases
  bypass the automatic selection filters.
- `fallback = true` reserves a backend until no healthy primary is eligible.
  `timeout` limits the whole upstream request in seconds. Its default is
  the server's `idle_seconds`.
- `priority` uses configuration order. `round_robin` rotates eligible peers.
  `adaptive` initially samples eligible peers, then minimizes moving average
  elapsed time multiplied by one plus active requests. Latency buckets are
  short plain, long plain, short tool and long tool, split at 4,096 bytes.
  Metrics reset on restart. The router learns response time, and only the
  configured rules define task suitability.
- Connection failures, HTTP 408, 429 and 5xx, or unusable non-streamed
  replies trigger another eligible backend and a ten-second cooldown.
  Other client errors are returned directly. Non-streamed bodies are
  limited to 16 MiB. SSE responses pass through as received. Once streaming
  starts, the router cannot retry or assess correctness.

### PMAI compatibility

Pocket Mai reserves `auto` for client-side selection. Use the equivalent
`cfllm-auto` alias to delegate that decision to the gateway. PMAI may
send `reasoning_effort` for an unfamiliar alias. The example sets
`drop_effort = true` on both Gemma backends to omit that top-level field.
Other providers receive it by default.

```sh
pmai --base-url http://127.0.0.1:8180/v1 --model cfllm-auto --api-key local \
  --tool-approval ask 'Use files_read to read README.md and reply with its first line.'
```

## Rebuild and evaluate as activity changes

[The worker](../tools/gemma-evolve.py) can compare an existing candidate
against the parent, build one revision, or watch the calibration snapshot.
The supplied [smoke cases](../tests/data/gemma4-heldout.jsonl) cover short
answers, JSON, literal code and a tool call. Replace them with independent
checks from your workload before enabling automatic serving. Each JSONL
line has a unique `id`, a `prompt` or full chat `request`, an optional
`limit`, and exactly one expected `text`, `json` or `tool` value.

```sh
python3 tools/gemma-evolve.py --candidate build/models/gemma4-code-16128.gguf \
  --checks tests/data/gemma4-heldout.jsonl --repeat 3 --assistant
```

For continuous use, start the parent with `CFLLM_G4_PROFILE` and start
the router as above. Leave port 8182 free for the worker. Point the worker
at the same profile and at your own independent test file.

```sh
python3 tools/gemma-evolve.py --profile build/coding.stats \
  --checks my-heldout.jsonl --directory build/specialists --width 16128 \
  --every 8192 --watch --serve-port 8182 --context 8192 --assistant
```

The worker checks every 30 seconds. After each additional 8,192 evaluated
rows it freezes a profile snapshot, builds a new GGUF and runs two private
loopback servers, alternating parent and candidate order. Evaluation has
profiling disabled. Both models must pass every case and every repetition.
The median of paired parent/candidate elapsed-time ratios must reach
`--min-speedup` (default 1.05). The JSON report records timings, test IDs,
pass/fail, checkpoint size, profile digest and selection. Check the report
for variance and use enough repetitions. No generated code is executed.

With `--serve-port`, the worker starts the latest accepted revision and
restarts that listener after a newly accepted build. The router can use
the parent during the change. A restart can interrupt an in-flight call.
Omit `--serve-port` to build and grade only. Omit `--watch` for one run.
Select `--selection blocks` to compare the block variant. Reports and
GGUF revisions remain on disk for review and rollback. Budget roughly
15 GB per candidate at width 16,128 and RAM for the evaluation workers.
The worker defers new builds when free space falls below the parent size
plus 1 GiB. Keep a separate output directory per deployment.

## Thor experiment, December 29, 2026

The pinned Q4_K_M baseline occupied 18,323,733,440 bytes. Re-encoding
its Q6_K tensors as Q4_K produced 17,287,670,720 bytes. Three alternating
short requests gave medians of 7.01 and 6.95 decode tokens/s respectively
without the assistant. The pure Q4_K copy passed the two-turn CUDA weather
test. There was no clear speed gain from conversion alone.

The calibration set below produced 210 evaluated rows on the parent without
the assistant. Start from an unused activity filename to repeat the run.

```sh
export CFLLM_G4_PROFILE=build/coding.stats
./cfllm --cuda --no-mtp -n 16 run gemma4:31b 'Write a C function to reverse an array of integers in place. Include a short example.'
./cfllm --cuda --no-mtp -n 28 run gemma4:31b 'Give an example Python function for computing a running mean.'
./cfllm --cuda --no-mtp -n 28 run gemma4:31b 'Describe how to compile and run a test in a simple C makefile.'
./cfllm --cuda --no-mtp -n 28 run gemma4:31b 'Give the first 10 primes as a JSON array with no explanation.'
unset CFLLM_G4_PROFILE
```

At 16,128 channels, individual selection retained 99.81% of squared
activation energy averaged over layers, with 98.70% in the worst layer.
Whole-block selection retained 97.49% and 85.90%. Both GGUFs occupied
15,173,935,040 bytes. With the local assistant, each model ran the four
held-out smoke cases twice against the parent. The channel candidate
passed eight of eight and had a 1.19× median paired end-to-end speedup.
The block candidate twice missed the required JSON format for the Python
slice. That candidate failed the acceptance gate.

For a separate workload comparison, both servers used a 4,096-token
context, CUDA and the local Gemma assistant. Run
`./cfllm bench -p PORT --cases tests/data/bench-gemma4.jsonl` in parent, candidate,
candidate, parent order. The table shows both observed decode rates in
tokens per second. It excludes the first token and prompt processing.

| Request | Decode tokens | Parent | Channel candidate | Same message digest |
|---|---:|---:|---:|---|
| Insertion sort | 47 | 26.09, 26.07 | 19.51, 19.46 | Yes |
| Weather tool | 11 | 12.07, 12.23 | 14.57, 14.55 | Yes |
| Rain explanation | 31 | 11.51, 11.44 | 9.93, 9.90 | No |
| Verbatim checklist | 157 | 69.08, 68.72 | 78.14, 78.63 | Yes |

The compact copy won on verbatim copying and the weather call. The full
model won on code and prose. The example routes only short verbatim
requests to the specialist and leaves broader tool handling to the parent.
These are small, machine-specific trials on a shared host. Recheck both
speed and quality before expanding eligibility.

## Diagnose speculation

Set `CFLLM_G4_TRACE=1` on a local server to log each decode pass to stderr.
The trace omits token IDs and text. Count the passes between `Gemma decode
begin` markers. Each target pass advances by `matched + 1` rows, including
the target correction or bonus prediction, which can be a stop token.
Compare the sum of `draft_ms` and `target_ms` against the number of emitted
tokens. A narrower network can lose if it needs more target passes or
spends more time drafting tokens it rejects. Try `--no-mtp` to remove the
assistant while keeping prompt lookup.

## Learn draft continuations during inference

```sh
CFLLM_G4_TRACE=1 ./cfllm --learn etc/gemma4.toml
# Or persist across restarts in a private directory for a single trusted user
mkdir -p -m 700 build/personal
./cfllm --learn=build/personal/parent.replay etc/gemma4.toml
```

Replay is off by default. Use `--learn` to keep drafts in memory for the
lifetime of the server or a `run ... --chat-stream` process. A single
`run` needs a file to reuse examples on the next invocation. To persist
data use `--learn=FILE` with the equals sign. Paths on the command line
are relative to the working directory.

In the existing `[gemma4]` table, set `learn = true` or `learn = ":memory:"`
for memory, `learn = "../build/personal/parent.replay"` for a file relative
to the TOML file, or `learn = false` to disable live updates. The CLI takes
precedence over TOML, followed by `CFLLM_G4_LEARN` (`:memory:` or a path).
`--no-learn` disables replay even if both are set. Calibration and assistant
adaptation use their own settings. Replay leaves the base weights intact.
To start a full or compact Gemma checkpoint with [reviewed teacher
examples](tune.md#start-with-reviewed-teacher-examples), use
`--learn-from build/student/forecast.jsonl` or set
`learn_from = "../build/student/forecast.jsonl"` in the same TOML table.
The worker tokenizes each assistant turn with the current checkpoint.
The examples stay read-only. By default the resulting draft history stays
fixed. Set `learn = false` for this behavior even with `CFLLM_G4_LEARN` set.
Use `--learn` to add new replies in memory. With `--learn=FILE`, existing
live replies take precedence over seeds in the 64-turn window and only
live data goes into that binary snapshot. Keep the two files separate.
`--no-learn` skips the configured import and live updates.

Run `python3 tests/gemma-replay.py` with the cached CUDA model to check
precedence, repeated drafts, restart and failed writes.

A file contains **reversible token IDs**, including
parts of prompts, replies, tool schemas, arguments and results. Use only on
traffic you intend to train on. Keep the directory private, use a separate
path per model and user, and stop the server before deleting a snapshot to
forget its history. The memory setting forgets on exit. The held-out
evaluation workers ignore both learning and profiling environment variables.

The learner retains 64 requests, each with the last 128 prompt tokens and
the first reply tokens that fit into 512 total positions. It fits a
variable-order next-token model on target emissions after each request.
At decode time the longest matching suffix (8–128 tokens) must have a
unanimous continuation. It can propose up to 31 tokens per pass, within
the normal budget, sample and KV limits. See `source=learned` in the trace.
Each proposal is checked by the active target on the usual CUDA Tensor Core
path. A miss emits the target correction. New contexts fall back to prompt
lookup, the installed assistant or ordinary decoding. Batched and single-row
arithmetic differ, so a change of verification width can affect close calls.

After two distinct tool examples, changes to a city, forecast duration
and temperature unit can all appear in one draft. The shared
[tool argument learner](tune.md#learn-verified-qwen3-drafts-in-memory)
checks agreement and re-encodes each replacement. A proposal can span
up to 128 tool tokens, verified in successive batches. The caller stays
responsible for executing tools.

For greedy CUDA Tensor Core requests, the last batch can hold up to
96 rows, with up to 64 changed prompt tokens and 3–63 learned tokens.
An earlier prompt batch or a later verification batch can cover up to
64 rows. The worker reuses the matching
KV prefix up to the changed argument, retaining at least two prompt
rows for batched arithmetic. A ring wrap can shorten reuse. Look for
`Gemma prefill source=learned` in the trace.

A one-row final tile uses FP32. An immediately repeated, identical
prompt can reuse its first prediction after a completed greedy response
if enough learned tokens are available for the next verification tile.
Any intervening prompt invalidates this shortcut. Sampling, guided
output and calibration skip both optimizations.

Measure elapsed time for the complete reply when comparing these runs.
Verification in the prompt tile counts toward time to first token.
The HTTP decode rate excludes tokens already verified in that tile.
The worker still checks the entire proposed prefix and resumes from the
first correction. Tool arguments can change from one request to the next.

### Adjust assistant rankings during a request

```sh
CFLLM_G4_ADAPT=1 CFLLM_G4_TRACE=1 ./cfllm --mtp etc/gemma4.toml
```

This separate experiment works with the CUDA assistant on greedy requests.
It can run alone or alongside `CFLLM_G4_LEARN`. Only the first rejected
assistant prediction has a valid target correction. If both tokens won
their respective 512-token GPU reduction slices and their scores differ by
at most three logits, the adapter learns a pairwise correction on the
assistant's normalized 1,024-dimensional feature vector. It keeps up to
64 corrections in memory and expires them on exit. Treat those features
and token pairs as private too.

Only reuse a correction when both candidates recur, the original winner
is one of them and feature cosine similarity reaches 0.9. The change is
weighted by similarity to the fourth power and capped at two logits per
candidate. This changes only proposals. With tracing enabled, `updated`
counts new corrections. `gained` and `lost` compare the adapted and original
guesses at the same verified positions. A local win can still leave the
number of target passes unchanged. The feature transfer and ranking cost
extra time, so benchmark the adapter separately.

## Automate distillation and serving

The following example starts a private learning parent on port 8181. It
**records ordered tokens on disk**. Use trusted traffic and an independent
check file. The supplied checks are a small smoke test. Both ports should
be free. If you already run a collecting parent, omit `--parent-port` and
point `--profile` and `--distill` at its snapshots.

```sh
python3 tools/gemma-evolve.py --watch --assistant --context 8192 \
  --parent-port 8181 --serve-port 8182 --directory build/personal \
  --profile build/personal/parent.stats --distill build/personal/parent.replay \
  --width 16128 --every 8192 --checks tests/data/gemma4-heldout.jsonl
```

Send requests to port 8181 or start `./cfllm etc/auto.toml` in another
terminal for routing. The parent learns verified drafts immediately.
The worker checks for new data every 30 seconds. Once the activity
threshold is met, it needs a changed replay with at least two distinct
prompt prefixes. It freezes both files, checks they belong to the same
parent and builds from that parent. The report includes both snapshot
digests, the example count and the distinct prompt count. The original
GGUF is read-only.

During a build, two short-context CUDA workers process the same recorded
tokens, including prompt context. Tensor Cores can process 64 rows per
batch. Consecutive examples can share whole 32-row prompt tiles. Each
checkpoint retains its own KV. Keeping both sets of matching features
costs up to 315 MiB of extra host memory at 128 shared tokens. Failure to
allocate that buffer disables reuse. CPU workers accumulate disjoint
layers in the original token order, assigning every observation to the
current example's split.

On Thor, six forecast examples shared 96 reusable tokens. With the
16,128-channel student, fitting 614 training and 306 validation tokens
took 17.0 s with independent forwards, 9.2 s with prefix reuse and 8.0 s
with parallel CPU accumulation as well. These warm measurements exclude
file export and end-to-end evaluation. All fitted weights matched.

At each layer compare the normalized feed-forward contribution before
the residual add. For each
dimension, the compact contribution is `y` and the parent contribution is
`t`. Fit a fractional change `d` to the compact RMSNorm weight by minimizing
`sum((t - (1+d)*y)^2) + ridge*d^2`. The ridge is one quarter of mean
per-dimension energy in that layer, with a small floor. Limit each change
to ±10%. Reserve every fifth distinct prompt starting with the first for
validation. Repetitions stay together. Write a layer only if its rounded
FP32 weights reduce validation error at fixed inputs. The 60 layers have
322,560 such weights in total. Attention, embeddings, tokenizer and
quantized matrix weights stay fixed during this fit.

The internal validation compares branch outputs at the original layer
inputs. Changes in early layers can affect later layers, so the worker
also runs the independent end-to-end checks and speed gate described
above. Evaluation disables learning, profiling and assistant adaptation.
Only a passing revision can replace the selected specialist. When
`--distill` is active, each serving specialist starts with an empty
in-memory draft learner. It never writes to the parent's training data.
The parent stays available if a build fails or a candidate fails checks.
Stop the worker to stop its managed servers. Restart with the same options
and directory to resume. Keep disk space for each retained GGUF. At width
16,128 each revision takes about 15.17 GB. The worker leaves old versions
and reports in place and defers builds under disk pressure.

To create one file without starting the watcher, collect both snapshots
on the same server and use a new destination.

```sh
mkdir -p -m 700 build/personal
CFLLM_G4_PROFILE=build/personal/parent.stats CFLLM_G4_LEARN=build/personal/parent.replay \
  ./cfllm etc/gemma4.toml
# In another terminal, after collecting several distinct requests
./cfllm compact gemma4:31b build/personal/parent.stats build/personal/trial.gguf \
  16128 channels --distill build/personal/parent.replay
python3 tools/gemma-evolve.py --candidate build/personal/trial.gguf --assistant \
  --checks tests/data/gemma4-heldout.jsonl --repeat 3
```

### What changed on Thor

With the original activity profile and the ordinary 16,128-channel
candidate, the server trace showed the following target pass counts.
The repeat column uses the online continuation learner after one exposure
to each case in `tests/data/bench-gemma4.jsonl`. Each repeated message digest
matched that model's initial response.

| Request | Parent with assistant | Compact with assistant | Compact repeat with learned drafts |
|---|---:|---:|---:|
| Insertion sort | 6 | 9 | 2 |
| Weather tool | 3 | 3 | 1 |
| Rain explanation | 9 | 14 | 1 |
| Verbatim checklist | 6 | 6 | 5 |

On insertion sort the parent accepted 41 of 50 proposals and the compact
model accepted 38 of 65. The compact repeat accepted 45 of 45. On a
separate Paris-to-Madrid tool request, the target rejected the learned
city and supplied the correct one. Run `python3 tests/gemma-learn.py`
with the local CUDA checkpoint to test corrections and a server restart.

In a separate six-request test without replay, the online assistant
adapter saved one pass on repeated insertion sort, from nine to eight.
The repeated rain explanation still took fourteen. Rewording the code
request and changing rain to snow gave no pass reduction. Keep this
adapter optional until measurements support it for your workload.

One actual rebuild used the 210-row activity profile above and 712 replay
tokens from seven benchmark requests. There were four distinct prompts.
With 560 training tokens and 152 validation tokens, 42 of 60 layers passed
the internal gate. Total squared error at frozen inputs fell from
5,100,678 to 4,920,394 (3.53%). The new GGUF passed the four independent
smoke cases twice, with a 1.198× median paired end-to-end speedup over
the parent. The earlier pruned candidate had a similar result. These
tests establish neither a general accuracy gain nor a speed gain from
fine-tuning alone. GPU contention varied sharply during the run.

For the fitted GGUF, I enabled both in-memory options and ran the four
benchmark requests twice at a 4,096-token context. The first cycle used
an empty online history. These prompts occurred in the fitting replay,
so the table measures reuse on familiar inputs. The rates exclude prompt
processing and the first generated token.

| Request | First cycle, tok/s | Exact repeat, tok/s | Target passes, first → repeat |
|---|---:|---:|---:|
| Insertion sort | 4.56 | 50.96 | 8 → 2 |
| Weather tool | 6.28 | 21.31 | 3 → 1 |
| Rain explanation | 4.64 | 57.23 | 11 → 1 |
| Verbatim checklist | 35.24 | 32.44 | 6 → 5 |

All four repeat digests matched their first cycle. The fitted rain reply
differed from the parent's. Even the repeat with fewer passes can take
longer when the time per pass changes. Compare rates over multiple runs
under representative load before choosing a serving policy.
