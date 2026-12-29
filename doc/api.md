# HTTP API

Use an OpenAI-compatible client with the base URL `http://127.0.0.1:PORT/v1`.
Choose the port for your [server profile](serving.md#local-profiles).
Check readiness at `GET /health` on the server root. Use `GET /v1/models`
for the model ID and context length. The table covers native servers.

[Decisions](#system-one-decisions) · [Streaming](#stream-a-reply) ·
[Tools](#tool-calls) · [Structured JSON](#structured-json) · [Usage and timing](#usage-and-timing)

| Local model ID | `POST /v1/chat/completions` | `POST /v1/completions` |
|---|---|---|
| [`gemma4:31b`](getting-started.md#gemma-4-31b) | Text chat with history, [tools](#gemma-4-tool-calls) and streaming | No |
| [`flash`](flash.md) | GGUF chat with guided tools, history and streaming | Yes |
| [`inkling-2-mini-sq-15-abliterated`](gpu.md) | Native SQ15 chat with guided tools and streaming | Yes |
| [`stories260K`](getting-started.md) | One user message or short guided tool history | Yes |
| [`qwen3-8b`](gpu.md) | Text chat with history, tools and streaming | No |
| [`gpt-oss:20b`](gpt-oss.md) | Yes | No |
| [`qwen4`](qwen4.md) | Yes | Yes |

Only [forwarding profiles](serving.md#forward-requests) accept
`POST /v1/responses`. Proxied requests depend on the upstream provider's
capabilities.

## System One decisions

Use `POST /v1/systemone` to choose among named options, estimate a
probability, or score an ordered scale. A decision does not execute a
tool or generate its arguments. Keep a chat model for those arguments
and the final answer.

Every native text server accepts this endpoint alongside chat. Use the
same base URL and model ID as for chat. No decision checkpoint, training
step, or server flag is required.

Find the port in the [local](serving.md#local-profiles) or
[GPU](gpu.md#choose-a-profile) profile table. Allow time for prompt
processing. A cold Inkling request can take several minutes on a busy machine.

For [Tev1](https://ollama.com/library/tev1), start Ollama on port 11434
and run the [System One profile](../etc/systemone.toml).

```sh
ollama pull tev1:0.8b
./cfllm etc/systemone.toml
```

In another terminal, try a tool decision.

```sh
curl -sS http://127.0.0.1:8191/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "tev1:0.8b",
    "state": "What is the weather in Madrid?",
    "questions": {
      "tool": {
        "type": "choice",
        "instructions": "Select the single tool needed next.",
        "criteria": {"none": "No tool required", "weather": "Get the current weather for a city"}
      }
    }
  }'
```

Read `answers.tool.choice`. Each question has a name, a `type`, and
`instructions`. Multiple questions can use the same `state` string,
object or array in one request. Native models report `usage.input_tokens`
and `usage.output_tokens`. Forwarded responses depend on provider usage data.

| Type | `criteria` | Result under `answers.<name>` |
|---|---|---|
| `choice` | Object with option names and descriptions | `choice`, `probabilities`, `confidence` |
| `noul` | Optional object describing `"true"` and `"false"` | `noul` is the probability of true |
| `score` | Ordered descriptions such as `["poor","fair","good"]` | `score` is the expected zero-based index, with `legend`, `probabilities` and `confidence` |

Native servers advertise `decision` in `GET /v1/models`, `GET /api/tags`
and `POST /api/show`. The Ollama profile relays its upstream catalog.
Clients filtering for local GGUF decision models may hide other formats
or regular chat models. Use the explicit model ID in that case.
For PMAI, keep your current chat provider and configure the tool selector.

```text
/provider add decisions http://127.0.0.1:8191 --kind systemone
/model list decisions
/model -tool decisions::tev1:0.8b
/set tool.systemone true
```

### Where decision scores come from

Native servers process one non-thinking prompt per question and apply
softmax to the candidate letters before sampling. The shared decoder
combines single tokens such as `A` and ` A` that represent the same
answer. Gemma 4 reads just the requested letter rows from its tied
output weights. A missing label with a reduced vocabulary produces a
400 error. Increase `--vocab` or use the full vocabulary.

Input usage counts all rendered prompts including cached tokens. Output
usage is zero. Native requests allow up to 64 KiB, 1–64 questions,
2–26 choices or 2–10 score levels, without images or streaming.

The loopback relay tries the upstream decision API first. When that
server reports an unsupported endpoint or decision model, cfllm can
adapt the same server's chat API using libcurl. This also works for an
explicit [router alias](gemma-specialization.md). Check the response's
`scoring` field for the method used by the adapter.

| `scoring` | How cfllm obtains the distribution |
|---|---|
| `top_logprobs` | Requests one token per question and checks the top 20 token scores for every candidate letter. |
| `model_reported` | If the list is incomplete, a question has more than 20 options, or the provider lacks log probabilities, requests numeric ratings in JSON and normalizes them per question. |

The adapter tries a JSON schema, then plain JSON if the provider rejects
the schema. Incomplete, all-zero, or out-of-range ratings fail. The
adapter can make several calls within the upstream timeout and includes
reported token usage across successful calls. Treat model-reported
ratings as estimates. Confidence measures concentration, and even a
confident model can be wrong. Evaluate your model on representative
examples before relying on it for tool approvals.

To check a local server with real weights, run
`python3 tests/systemone.py --profile etc/qwen4-exuo.toml -j 1 --no-warmup`
or substitute another profile. This checks discovery, decisions and
ordinary chat on the same worker.

To time local REST calls with real models, run
`python3 tests/systemone.py tev1:0.8b 30` or
`python3 tests/systemone.py gemma4:31b 8` from the repository root.
The Gemma benchmark needs CUDA. The test starts a temporary cfllm server,
reports the first tool call separately, then measures sequential requests
with varying inputs. An already resident Ollama model stays warm across
cfllm restarts. Measure latency per request, since decisions can return
zero generated tokens.

## Stream a reply

Start [TinyStories on port 9000](getting-started.md#serve-the-same-model).
In another terminal, try a chat request with server-sent events (SSE).

```sh
curl -sS -N http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "stories260K",
    "messages": [{"role": "user", "content": "Once upon a time"}],
    "max_tokens": 16,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

Read text from `choices[0].delta.content`. With `include_usage` the last
JSON event contains usage and timing data before `[DONE]`. Omit `stream`
and `stream_options` to receive a single JSON response.

## Tool calls

Use `POST /v1/chat/completions` with OpenAI function definitions. Your
client executes calls and sends back the assistant message followed by a
`tool` message with the matching `tool_call_id` and text result. Keep
the tools in subsequent requests. Use the full vocabulary for code and
exact file contents. An abbreviated vocabulary can change identifiers.

See the [GPU tool loop](gpu.md#tool-calls) for a complete client that
discovers the loaded model and returns the result of a function call.
[Native Inkling](../etc/gpu/inkling-native.toml) uses the guided decoder
with greedy sampling. [Inkling with Strata](../etc/gpu/inkling.toml)
forwards requests to the local Strata server.

This example uses [GPT-OSS on its default port](gpt-oss.md#start-the-server).

```sh
curl -sS http://127.0.0.1:8184/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gpt-oss:20b",
    "messages": [{"role": "user", "content": "Check the build status."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "build_status",
        "strict": true,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": false}
      }
    }],
    "tool_choice": "required"
  }'
```

`tool_choice` accepts `auto` (default), `none`, `required`, or a named
function such as `{"type":"function","function":{"name":"build_status"}}`.
Guided decoding defaults to one call per turn. Set `parallel_tool_calls`
to `true` for up to 64 independent calls, including repeated calls to the
same function. A completed batch arrives together, with a different
`index` per streamed call. Submit every result before the next turn. Ordinary non-strict
automatic requests use the native Qwen templates. Qwen3 and Qwen4 can
return multiple calls. Set `parallel_tool_calls` to `false` to stop at the
first valid call. Return a contiguous group of tool messages after the
assistant, one per call ID. The gateway matches up to 64 results per turn
in any order and rejects missing, duplicate and unknown IDs.

For parallel calls, append the complete assistant message once. A client
can run independent functions concurrently. It must return a text result
for every ID, including any tool error, before continuing the conversation.

```python
messages.append(reply)
for call in reply.get("tool_calls", []):
    messages.append({"role": "tool", "tool_call_id": call["id"],
                     "content": results_by_id[call["id"]]})
```

The native parsers can remove trailing commas outside strings and unwrap
one extra JSON string around structured arguments. Recovered calls still
need to pass the declared function and schema checks. Tool history may
contain the same recoverable formatting errors. The gateway never runs
a function on the client's behalf.

### Gemma 4 tool calls

[Start Gemma 4](getting-started.md#serve-gemma-on-cuda) with
`./cfllm --cuda etc/gemma4.toml`. Here is a complete two-turn example.
The client checks the call, supplies a fixed test observation and sends
the full history back to the same endpoint.

```python
import json
from urllib.request import Request, urlopen

url = "http://127.0.0.1:8181/v1/chat/completions"
messages = [{"role": "user", "content": "Use weather to get the current temperature in Paris."}]
tools = [{"type": "function", "function": {
    "name": "weather", "description": "Get current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]

def chat():
    body = {"model": "gemma4:31b", "messages": messages, "tools": tools}
    request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request) as response:
        return json.load(response)["choices"][0]["message"]

reply = chat()
call, = reply["tool_calls"]
fn = call["function"]
if fn["name"] != "weather" or json.loads(fn["arguments"]) != {"city": "Paris"}:
    raise ValueError("Unexpected tool call")
messages.append(reply)
messages.append({"role": "tool", "tool_call_id": call["id"], "content": "17 degrees Celsius."})
print(chat()["content"])
```

Gemma uses its native tool template. The server validates each complete
call against the declared parameters before sending it. HTTP returns
`function.arguments` as a JSON string and sets `finish_reason` to
`tool_calls`. Streaming clients read complete calls from
`delta.tool_calls` with a zero-based `index`. Set `parallel_tool_calls`
to `false` for one call per turn. Return one matching result per call.
Use `auto` on the follow-up turn to let Gemma answer.

For local scripts, pass the same `messages` and `tools` to the CLI.
Try the [weather request](../tests/data/gemma4-weather.json) or use
`--chat -` to read JSON from standard input.

```sh
./cfllm --cuda -n 64 run gemma4:31b --chat tests/data/gemma4-weather.json
```

The CLI prints one assistant message with arguments as a JSON object,
as in Qwen3. Use `--chat-stream -` to keep the checkpoint open, writing one
full request per line and reading one assistant message per line. The CLI
accepts up to 4 MiB per request and defaults to 128 new tokens in chat
mode. Set the limit with `-n`. The chat template, tools, history and
generation must fit the [configured context](getting-started.md#choose-a-context-size).
Include room for the stop token. The CLI rejects incomplete answers.

Use text messages and up to 32 functions. Function names and property names
accept ASCII letters, digits, underscores, dots and hyphens. Give properties
explicit JSON types. The supported schema includes nested objects, arrays,
`minItems`, `maxItems`, required fields and enums. Unsupported constraints
are rejected. Message content may be a string or a list of text parts.
[PMAI](getting-started.md#use-pmai-with-tools) uses a list for file contents.
Historical calls still need matching results if the client removes a tool.
Only tools declared on the current turn can be called. CFLLM never executes
a function on the caller's behalf.

### Reasoning with automatic tools

With automatic tools, GPT-OSS on Metal can reason before choosing a
function or answering. It defaults to low effort. Low, medium and high
allow 128, 256 and 512 reasoning tokens respectively. An explicit
`max_reasoning_tokens` overrides that allowance. Reasoning uses at most
one third of the total output budget. Requests with an explicit limit
below 64 tokens, zero reasoning budget or effort off skip this phase.
Required calls and standalone JSON output start directly in the schema.
The CUDA and HIP GPT-OSS decoder uses the final channel directly.

## Structured JSON

For a JSON object, set `response_format` to `{"type":"json_object"}`.
To require a boolean `ok` field, include this object in the chat request.

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "status",
      "schema": {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"]
      }
    }
  }
}
```

### Schema and streaming limits

Flash, native Inkling, GPT-OSS, Qwen3, Qwen4 and TinyStories share a token filter for guided requests.
It enforces object roots, declared properties, required keys, nested
arrays with `items`, primitive types, type lists, scalar `enum` and
`const`. Objects with declared fields use only those fields. Limits
are 64 fields or choices per rule (63 automatic tools, or 62 when
parallel calls are enabled), 32 JSON levels and two consecutive whitespace bytes outside
strings. Strict tools and response schemas reject unsupported constraints
such as references, patterns and numeric bounds. Non-strict tools may
include extra hints that the decoder does not enforce.

For guided requests, SSE sends complete validated calls or an answer before
the finish event. Reaching the token limit mid-object returns `length`
without a partial call.
Allow room for the tool definitions, history and reply. TinyStories has
only 512 tokens and is useful for testing the protocol. Model skill
still determines which tool and argument values it chooses.

## Usage and timing

Local generation responses include a top-level `timings` object alongside
`usage`. For streaming, request `stream_options.include_usage` and read
the final usage event. The server reports uncached input tokens in
`prompt_n` and prompt processing time in `prompt_ms`. Decode uses
`predicted_n`, `predicted_ms` and `predicted_per_second`. The first
prediction comes from prefill. Replayed tokens also contribute no new
decode work. The rate is zero when there is no timed decode interval.

For native chat, send the complete message history on each turn. No
session ID is required. The server checks the token IDs after rendering
the template, so keep the system message and tool order stable when
their contents are unchanged. A new connection can reuse an idle
worker's state. Other requests can replace that state, and a server
restart clears it. Cache hits are optional and never supply missing
messages.

Read `usage.prompt_tokens_details.cached_tokens` for the number of prompt
positions reused. Together with `timings.prompt_n` this adds up to
`usage.prompt_tokens`. A decoder may process the last row or tile again
to obtain the first prediction. Prefix reuse primarily reduces the wait
for that prediction.

The client also waits for prompt processing, hidden reasoning and delivery.
Measure time to the first visible token and total request time separately.
`usage.completion_tokens_details.reasoning_tokens` counts reasoning text
without exposing it. A zero value lets clients recognize direct answers.

Generated tokens per second go to stderr. Local elapsed time includes
prompt processing and excludes model loading. Forwarded requests include
upstream latency and require reported usage counts. For SSE, request
`"stream_options":{"include_usage":true}` if the provider supports it.
Use `-q` to suppress timing and startup output.

See [tests and benchmarks](testing.md#measure-a-conversation) to compare end-to-end response times.
