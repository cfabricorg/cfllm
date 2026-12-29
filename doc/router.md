# Serve several models through one API

The router listens on loopback. Each local model runs in its own cfllm
process. HTTP providers can be other cfllm servers, Ollama or an
OpenAI-compatible service. The router uses the Python 3.11+ standard
library and needs no GPU. Run the commands below from the repository root.

## Choose who starts the workers

To let cfllm start workers on first use, run

```sh
./cfllm router --supervise --check etc/router.toml
./cfllm router --supervise etc/router.toml
```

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
`inkling` uses native SQ15 and `stories260K` uses the CPU GGUF. You can
still start a worker with `./cfllm etc/gemma4.toml`. Attach mode uses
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
`max_rows`. Collection requires a single user message, an optional system
message, a complete text answer and a stop finish reason. Streaming,
tools, private requests, explicit pins and incomplete responses are excluded.
Use a separate file for each student. Keep one writer per file.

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
