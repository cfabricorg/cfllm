# Serve several models through one API

The router listens on loopback. Each local model runs in its own cfllm
process. HTTP providers can be other cfllm servers, Ollama or an
OpenAI-compatible service. The router uses the Python 3.11+ standard
library and needs no GPU. Run the commands below from the repository root.

## Choose who starts the workers

To let cfllm start workers on first use, run

```sh
./cfllm inspect etc/router.toml
./cfllm etc/router.toml
```

For configs with `[provider.NAME]`, these commands are shortcuts for
`router --supervise --check` and `router --supervise`. The same applies to
the learning examples. Review their data collection settings before use.

The [sample](../etc/router.toml) expects the Gemma 4 and Qwen4 Exuo
checkpoints and optionally Ollama on port 11434. The offline check reads
the configuration and profiles. It doesn't load weights, contact providers
or create a history database.

To manage each process yourself, start these commands in separate terminals.

```sh
./cfllm serve gemma4:31b -p 8181
./cfllm serve qwen4 -p 9999
./cfllm router etc/router.toml
```

`serve` accepts a profile path or a shortcut. `qwen4` uses Exuo,
`inkling` uses native SQ15 and `stories260K` uses the CPU GGUF. The
[Flash profiles](gpu.md#choose-a-profile) also accept `gemma3:4b`,
`llama3.1:8b`, `qwen3:8b` and `qwen3:30b`. Use `qwen3-8b` for NVFP4.
You can still start a worker with `./cfllm etc/gemma4.toml`. Attach mode uses
each profile's port. Override it with an entry such as
`{profile="qwen4-exuo.toml", port=8182}` if you started Qwen4 on 8182.
Attached processes survive router shutdown. The existing
[fixed-alias router](../etc/auto.toml) still runs with `./cfllm etc/auto.toml`.
Both examples default to port 8180. Use `-p` to change the router port.

## Make requests

```sh
base=http://127.0.0.1:8180
curl -sS "$base/v1/models"
curl -i "$base/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "model":"auto", "messages":[{"role":"user","content":"Write a Python add function."}],
  "temperature":0, "max_tokens":64
}'
curl -sS "$base/v1/router/stats"
```

Pin `local::gemma4:31b`, `local::qwen4` or any listed `provider::model`
to bypass task selection and cross-model retries. Only the upstream ID
goes to the provider. The response keeps its original model field.
`X-CFLLM-Backend` identifies the selected model even when two profiles
share an upstream ID. The other routing headers are `X-CFLLM-Task` and
`X-CFLLM-Request-ID`.

Chat, tools, completions, responses and [System One](api.md#system-one-decisions)
use the same base URL. Each backend determines which request options it
supports. The router forwards server-sent events as they arrive. Once
streaming starts, the router never sends that request to another model.
For System One, pin a decision model such as `ollama::tev1:0.8b` or use a
regular model. If an external endpoint reports an unsupported decision API,
cfllm tries its existing chat scorer with the same model. Discovery clients
can also use `GET /api/tags` and `POST /api/show`.

## Add providers

Local profiles use paths relative to the router file. The section name
sets the public prefix. For instance, a CPU-only configuration after
`make fetch-stories` can contain just

```toml
[provider.local]
type = "cfllm"
models = ["stories260K"]
```

Use a URL for a separately managed server, including one on another
machine. Specify its OpenAI-compatible base URL, including the API prefix.
Plain HTTP is limited to loopback. Requests use the configured environment
variable for bearer authentication. Incoming client credentials stay at the
router. The following example makes a remote service available by name.

```toml
[provider.openai]
url = "https://api.openai.com/v1"
key_env = "OPENAI_API_KEY"
discover = true
auto = false

[provider.lab]
url = "http://127.0.0.1:9100/v1"
models = [{id="model-v2", name="fast", tools=true, capacity=2}]
```

`discover = true` reads `GET models` under the provider base at startup
and every `router.refresh_seconds` (default 60, zero disables the timer).
Static entries override discovered names and stay available across refreshes.
To expose only specific IDs, set `models` and leave discovery off. Set
`decision_only = true` on a model entry to keep it out of chat. Tev1 is
recognized automatically. A discovery failure preserves the last good
list. Check `GET /health` and refresh manually with
`curl -sS -X POST -d '{}' "$base/v1/router/refresh"`.

## Automatic selection and privacy

Both `auto` and `cfllm-auto` enable routing. With the sample configuration,
Tev1 classifies up to the last 4096 characters of the latest user text.
Each `[[router.tasks]]` entry supplies a name, description and eligible
model list. An optional case-insensitive substring `match` takes precedence
over classification. Missing or failed classification uses the ordinary
chat or tools pool. Set `decision_timeout_seconds` to change the five-second
classifier timeout. Direct System One requests use the regular provider
timeout, `timeout_seconds` (default 300).

The `adaptive` strategy starts with `default` or the task's model order,
then considers failed requests, memory pressure, queued and active calls,
cold starts, per-task latency and feedback. A resident model can win over
a cold preferred model. Set `strategy = "priority"` for ordered choices
or `"round_robin"` for rotation. Set `capacity` per model or provider to
limit simultaneous requests. Local profiles default to their worker count.
For replicas, register different names and put them in the same task.
Automatic selection can retry connection failures, invalid responses,
HTTP 408, 429 and server errors before delivery.

Automatic remote requests require `auto_remote = true` under `[router]`
and eligible remote models with `auto = true`. Naming a remote classifier
in `decision` also requires `auto_remote = true` for automatic classification.
Set `remote = true` on loopback proxies that send requests off the machine.
The router cannot infer what a separate service does downstream.

Use `X-CFLLM-Local-Only: true` or a top-level `"local_only":true` for sensitive
requests. This excludes remote classification, generation, retries and
teacher collection. A remote pin returns HTTP 403. Set `local_only = true`
under `[router]` for every request. Provider discovery carries no prompts.
The router has no client authentication. Use a trusted local machine and
review the logging and replay settings of the individual workers.

## Manage memory

Supervision assigns private loopback ports. Set `autoload = true` on
a provider or profile entry for startup loading. The supervisor retries
crashed workers with backoff and stops its own processes on SIGINT or
SIGTERM. An idle eviction stays unloaded until another request arrives.

Under `[workers]`, set `max_loaded` and optionally a total `memory_mb`
budget. Give every profile a `memory_mb` estimate in MiB that includes
weights, scratch space and context caches. The supervisor evicts the
least recently used idle workers first. Active requests keep their worker
through the final stream chunk. `min_free_mb` adds a free-memory check
before loading. It uses Linux available host memory and device 0 free
memory when reported by nvidia-smi. On Thor it uses unified host memory.
Estimates guide admission and cannot enforce a hard device allocation limit.
The router only controls its own workers.

The sample unloads idle workers after 900 seconds. Set `idle_seconds = 0`
to disable that timer. `queue_seconds` limits waiting for capacity and
`start_seconds` limits model startup. Inspect worker PIDs, active calls,
queued requests, evictions, crashes, draft imports and memory estimates
at `GET /v1/router/stats`.

### Predict the next worker

With room for more than one worker, enable predictive loading under
`[workers]` with `predict_after = 4` and `predict_confidence = 75`.
For each managed model the router remembers the next model used in its
last 64 transitions. After at least four observations, a model that
follows at least 75% of the time can start in a spare slot. This
background load never evicts a resident worker. The counters
`memory.prefetches` and `memory.prefetch_hits` show starts and subsequent
foreground uses. Transition history stays in RAM and excludes local-only
requests. The default `predict_after = 0` disables prediction.

An idle resident can be replaced when a cold alternative has better
quality or enough latency advantage to offset its measured startup time.
The `startup_ms` field reports the last supervised startup. Successful
model latency measurements start after admission, so the scheduler
charges startup time only when a cold load is required.

## Learn which model fits each request

Use [router-requests.toml](../etc/router-requests.toml) to learn from
`auto` chat traffic. It uses Gemma 4 as a reference and compares Qwen4
on a sample of local requests. Both profiles need their checkpoints and
enough memory for a second worker. To learn from feedback and timings
alone, set `compare_percent = 0`.

```sh
cfg=etc/router-requests.toml
./cfllm router --dataset status "$cfg"
./cfllm router --supervise "$cfg"
```

The example writes **`build/router/requests.jsonl`**. Each line contains
a request ID, task, qualified model ID, tags, a compact word signature,
elapsed milliseconds and outcome. A rating adds `score`. An automatic
comparison adds `agreement` and `against`. No raw prompt, response,
tool name or tool argument is saved in this dataset. Tags and signatures
can still reveal topics or repeated requests. Review the file before
sharing it. Generated files have mode 0600. The sample location is
ignored by Git.

### Inspect a decision

Use the same body for preview and generation. Preview runs locally without
loading models, sending prompts to providers or recording an observation.

```sh
base=http://127.0.0.1:8180
request='{"model":"auto","messages":[{"role":"user","content":"Debug this Python exception."}]}'
curl -sS "$base/v1/router/preview" -H 'Content-Type: application/json' -d "$request"
curl -i "$base/v1/chat/completions" -H 'Content-Type: application/json' -d "$request"
```

Preview shows the tags and eligible candidates in order, with similar
example counts, quality and latency estimates. It skips System One and
student trials. Add `"task":"coding"` in a preview to inspect a configured
task directly. The actual reply carries `X-CFLLM-Backend`,
`X-CFLLM-Matches` and `X-CFLLM-Request-ID`. Use the ID to
[rate the reply](#learn-from-traffic). Check `dataset_updated` in the
feedback result. Feedback applies once to a recent ID. It can only update
a row still in the writable file. Rate a staged request before approval.

### Review and version the dataset

Configure `[router.dataset]` in the router TOML. Select one mode.

| Mode | Rows used for decisions | Destination of new observations |
|---|---|---|
| `live` | Active file, including new observations | Active file |
| `review` | Approved file only | Pending file |
| `read_only` | Active file only | None. Disable automatic comparisons. |

For a Git workflow, replace the example's dataset section with this one.

```toml
[router.dataset]
path = "routes.jsonl"
mode = "review"
pending = "../build/router/pending.jsonl"
reference = "local::gemma4:31b"
compare_percent = 20
max_rows = 8192
```

Restart when changing the TOML. Paths are relative to that file.
Inspect `build/router/pending.jsonl`, edit scores and remove any rows
you want to discard. Preserve the generated IDs. Approval merges all
remaining pending rows into `etc/routes.jsonl` and empties the pending file.

```sh
./cfllm router --dataset status etc/router-requests.toml
./cfllm router --dataset approve etc/router-requests.toml
git add etc/routes.jsonl
git diff --cached -- etc/routes.jsonl
```

You can edit, restore or delete the active file while serving. Changes
apply on the next lookup. Removing all rows clears learned preferences.
Live mode starts recording again on the next eligible request. Delete
the pending file to discard unapproved observations. The router keeps
the last valid snapshot during a malformed edit and reports the error in
`GET /v1/router/stats`. Run `--check` to validate offline. At the file
limit new observations are counted under `dataset.dropped`. Prune the
file or raise `max_rows` to resume collection. Use one router writer per
dataset and version model names when you change the underlying weights.

You can also write a reviewed row directly. For example, to give Qwen4
a positive rating for Python debugging within the `chat` task, add

```json
{"task":"chat","model":"local::qwen4","tags":["lang:python","intent:debug"],"score":1}
```

A row without a signature matches requests containing all its tags.
The most specific matching manual ratings take precedence for that model.
Use the tags returned by preview. Only eligible models compete, so a
rating cannot enable an excluded or unavailable provider.

### How automatic selection learns

The router compares requests within a task using fixed intent, language,
tool set, context size and output format tags plus a 64-bit SimHash
of the latest user text. It uses up to 24 close timing observations and
24 close quality observations per candidate. Recent examples win ties.
Low scores and failed requests reduce preference. A high user rating can
outweigh a speed advantage. Queue pressure, startup cost, model eligibility
and transient cooldowns still apply. The SQLite history remains useful
for monitoring. Its task averages do not override the editable dataset.

At `compare_percent = 20`, one in five eligible completed answers schedules
a local comparison. When the reference answered, another eligible local
model tries the same request. Otherwise the reference checks the selected
model's answer. The router uses the [same graders](#compare-a-student-in-the-background)
and spare-capacity rules as student comparisons. Exact agreement is an
imitation signal. A wrong reference or a different valid answer can
mislead it. Use feedback or edit the score to correct it.
`GET /v1/router/stats` reports completed, skipped and failed comparisons.

Explicit model selections and local-only requests skip this dataset.
Distillation tasks use their existing shadow comparisons instead of
making a second comparison. Poor request-specific evidence can withhold
a student trial. The normal promotion checks and traffic cap still apply.
The separate distillation JSONL files contain training text and have
their own retention controls.

## Learn from traffic

To persist aggregate latency, failure and quality statistics, set
`history = "../build/router/stats.sqlite"` under `[router]`. This database
stores model IDs, task names and numbers. Rate a successful response once
using its request ID and a score from 0 to 1. The last 4096 unrated IDs
are kept in memory until restart.

```sh
curl -sS "$base/v1/router/feedback" -H 'Content-Type: application/json' \
  -d '{"request_id":"REPLACE_WITH_X_CFLLM_REQUEST_ID","score":1}'
```

**The separate [learning profile](../etc/router-learn.toml) saves prompts
and replies.** Use only with data you intend to retain. First
[build the compact Gemma checkpoint](gemma-specialization.md#build-and-run-a-smaller-gguf).
Then run `./cfllm router --supervise etc/router-learn.toml`. The normal
router sample has no teacher collection.

Each `[[distill]]` rule reserves a local student for a task. Eligible
automatic teacher responses append to a private 0600 JSONL file, up to
`max_rows`. By default collection requires a single user message, an optional
system message and a complete non-streamed text answer. Set `traces = true`
to include multi-turn chats, completed streams and sequential tool traces.
Local-only requests, explicit pins and incomplete responses are excluded.
Use a separate file for each student and one writer per file.

With `seed = true`, the supervisor starts the student with
[`--learn-from`](tune.md#learn-from-completed-server-replies) and reloads
it when idle after each batch. Qwen4 CUDA disables MTP and DFlash2 for
this mode. An import failure triggers a retry without the generated file
and sets `seed_error`. Each decoder verifies proposals with its own weights.
For adapter training, review the saved examples and use the existing
[training workflow](tune.md). The router never overwrites a checkpoint.

After 16 examples, the learning profile tries the student on 5% of
eligible automatic requests. Every five ratings with mean quality at
least 0.8 raises the share by five percentage points, capped at 75%.
A mean below 0.8 pauses delegation. With no ratings the trial share
stays fixed. Inspect `distill` in the stats response for row counts,
target percentages and write errors. Pin a student directly for evaluation.

## Compare a student in the background

Set these options inside a `[[distill]]` rule to start with teacher-only
traffic and evaluate a local student before delegating user requests.

```toml
shadow_percent = 25
min_checks = 8
min_quality = 0.9
max_slowdown = 1.15
grader = "auto"
```

Every fourth eligible teacher answer schedules a second inference. The
client receives the teacher answer without waiting for the comparison.
The router uses one background thread and a queue of four requests.
It skips work when the queue or worker is busy or loading would require
an eviction. A shadow uses the same request with streaming disabled.
It never executes tools or generated programs. Shadow replies stay out of
the training file. Use a student endpoint that runs locally.

The `auto` grader compares stripped text exactly, canonical JSON for
structured replies, Python syntax trees for Python fences and ordered
function names and decoded arguments for tool calls. It checks declared
names, required arguments, basic types, enums and nested fields. Choose
`json`, `python` or `text` for a fixed text format. Punctuation matters for
text. Different correct implementations can have different syntax trees.
Agreement measures imitation and does not establish factual correctness.

The example requires eight comparisons, at least 90% agreement, a median
student/teacher latency ratio at most 1.15 and the configured number of
teacher examples. Latencies exclude worker startup. Comparisons beyond
the minimum count alongside ratings for traffic increases. The quality and latency window
holds the most recent 32 comparisons or `min_checks`, whichever is larger.
Traffic growth counts all comparisons for the current revision.
A regression suspends delegation. The window starts fresh on restart and
after each adapter change. Inspect `distill[].shadow` for counts, skipped
work, errors, agreement and median slowdown. A malformed non-streaming
student answer can fall back to the teacher before delivery.

## Automatically train and roll back a Qwen3 adapter

**Only enable [router-train.toml](../etc/router-train.toml) for trusted
traffic.** Tool declarations, arguments, prior turns and tool results
may include private data. This profile retains them on disk and uses them
for training. Local-only applies to the whole request. Mark every turn
that contains sensitive history. Keep one router per training directory.

```sh
./cfllm router --supervise --check etc/router-train.toml
./cfllm router --supervise etc/router-train.toml
curl -sS http://127.0.0.1:8180/v1/router/stats
```

The example needs Gemma 4 and [Qwen3 NVFP4](../etc/gpu/qwen3.toml).
Choose `auto` for tool requests. The router stores eligible teacher
examples in `build/router/tools/examples.jsonl`. A tool turn must use
one declared call with a unique ID. Sequential calls need matching
observations before the next assistant turn. The router can retain a
single standalone call or a complete conversation ending in text.
Parallel calls, truncated streams and streams above 1 MiB are skipped
for collection. Streaming to the client continues independently.

Use independent validation prompts with known assistant answers. The
[six sample cases](../tests/data/coding-tools.jsonl) cover reading,
searching and editing files. Replace them with representative cases for
your tools. Each validation row uses the training JSONL format. The router
excludes held-out user messages from collection and rejects overlap in an
existing file. Changing the student profile, validation file or data path
requires a fresh adapter directory.

Under `[distill.train]`, `every = 32` triggers a new fit after 32 additional
examples. The job starts when requests are idle and one extra student-sized
slot fits the worker limits. It trains a fresh Qwen3 output LoRA on up to
`window = 128` recent rows for `epochs = 1`. The base checkpoint stays
read-only. When `max_rows` is reached, collection stops and any final
partial batch becomes eligible. Shadow checks can continue.

The router compares held-out loss and exact turns against the current
adapter or base. Loss must improve without losing exact turns or exact
tool turns. Two isolated workers then generate answers in sequence.
The candidate must preserve every passing case, meet `min_quality` and
stay within `max_slowdown`. `max_tokens` limits each validation answer.
The default `timeout_seconds` for a training command is 1800 seconds.

On success the router atomically updates the private `state.json`, keeps
the previous adapter for rollback and reloads the student when idle.
User traffic stays with the teacher until fresh shadow checks pass.
A startup failure, three consecutive shadow transport errors or failed
agreement or latency checks restore the previous adapter or base.
`distill[].training` reports the latest validation, current revision,
promotion and rejection counts, and evidence from the last rollback.
Other supported students can use shadow comparisons and verified draft
imports without enabling adapter training.
