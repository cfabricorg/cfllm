# HTTP API

Use an OpenAI-compatible client with the base URL `http://127.0.0.1:PORT/v1`.
Choose the port for your [server profile](serving.md#local-profiles).
Call `GET /health` to check readiness and `GET /v1/models` to see the loaded
model ID and context length.

| Local model ID | `POST /v1/chat/completions` | `POST /v1/completions` |
|---|---|---|
| [`gemma4:31b`](getting-started.md#gemma-4-31b) | Text chat with history and streaming | No |
| [`stories260K`](getting-started.md) | One user message | Yes |
| [`gpt-oss:20b`](gpt-oss.md) | Yes | No |
| [`qwen4`](qwen4.md) | Yes | Yes |

Only [forwarding profiles](serving.md#forward-requests) accept
`POST /v1/responses`. Proxied requests depend on the upstream provider's
capabilities.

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
The guided decoder emits one call per turn. Qwen4 retains its native
multiple-call template for ordinary non-strict automatic requests.

### Reasoning with automatic tools

With automatic tools, native GPT-OSS can reason before choosing a
function or answering. It defaults to low effort. Low, medium and high
allow 128, 256 and 512 reasoning tokens respectively. An explicit
`max_reasoning_tokens` overrides that allowance. Reasoning uses at most
one third of the total output budget. Requests with an explicit limit
below 64 tokens, zero reasoning budget or effort off skip this phase.
Required calls and standalone JSON output start directly in the schema.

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

GPT-OSS, Qwen4 and TinyStories share a token filter for guided requests.
It enforces object roots, declared properties, required keys, nested
arrays with `items`, primitive types, type lists, scalar `enum` and
`const`. Objects with declared fields use only those fields. Limits
are 64 fields or choices per rule (63 automatic tools plus the answer
option), 32 JSON levels and two consecutive whitespace bytes outside
strings. Strict tools and response schemas reject unsupported constraints
such as references, patterns and numeric bounds. Non-strict tools may
include extra hints that the decoder does not enforce.

For guided requests, SSE sends a complete validated call or answer before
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
