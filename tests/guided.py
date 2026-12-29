#!/usr/bin/env python3
"""Exercise a running native chat server without executing any tools."""
import json
import sys
from support import events as sse, request as post

port, model = sys.argv[1:]
port = int(port)
messages = [{"role": "user", "content": "Call ping with target local to get the status. Then report it."}]
schema = {"type": "object", "properties": {"target": {"type": "string", "enum": ["local"]}},
          "required": ["target"], "additionalProperties": False}
tools = [{"type": "function", "function": {"name": "ping", "parameters": schema, "strict": True}}]


def request(status=200, **options):
    body = dict(model=model, messages=messages, max_tokens=128)
    body.update(options)
    raw = post(port, "/v1/chat/completions", body, status, timeout=120)
    if status != 200:
        return raw
    return sse(raw) if options.get("stream") else json.loads(raw)["choices"][0]


def check_call(call):
    assert call["type"] == "function" and call["id"]
    assert call["function"]["name"] == "ping"
    assert json.loads(call["function"]["arguments"]) == {"target": "local"}


named = {"type": "function", "function": {"name": "ping"}}
choice = request(tools=tools, tool_choice=named, temperature=0.3, top_k=10, top_p=0.95, seed=7)
assert choice["finish_reason"] == "tool_calls", choice
call = choice["message"]["tool_calls"][0]
check_call(call)
events = request(tools=tools, tool_choice="required", stream=True, stream_options={"include_usage": True})
assert events[-1]["usage"]["completion_tokens"] > 0
assert events[-2]["choices"][0]["finish_reason"] == "tool_calls", events
calls = [c for e in events for d in e["choices"] for c in d["delta"].get("tool_calls", [])]
assert len(calls) == 1 and calls[0]["index"] == 0
check_call(calls[0])
short = request(tools=tools, tool_choice="required", max_tokens=1)
assert short["finish_reason"] == "length" and "tool_calls" not in short["message"]
fmt = {"type": "json_schema", "json_schema": {"name": "target", "schema": schema, "strict": True}}
reply = request(response_format=fmt)
assert json.loads(reply["message"]["content"]) == {"target": "local"}, reply
request(400, tools=[], tool_choice="required")
request(400, tools=tools, tool_choice={"type": "function", "function": {"name": "other"}})
if model == "gpt-oss:20b":
    # pmai serializes an assistant turn with no visible output as null.
    empty = {"role": "assistant", "content": None}
    interrupted = [{"role": "user", "content": "Hi"}, empty] + messages
    replay = request(messages=interrupted, stream=True, reasoning_effort="none", max_tokens=8)
    assert isinstance(replay, list) and replay[-1]["choices"][0]["finish_reason"], replay
    request(400, messages=[empty])
    request(400, messages=[{"role": "user", "content": None}])
    resumed = request(messages=interrupted, tools=tools, tool_choice="required")
    check_call(resumed["message"]["tool_calls"][0])
    events = request(tools=tools, stream=True, stream_options={"include_usage": True},
                     reasoning_effort="low", max_reasoning_tokens=8)
    details = events[-1]["usage"]["completion_tokens_details"]
    assert 0 < details["reasoning_tokens"] <= 8, details
    deltas = [c["delta"] for e in events for c in e["choices"]]
    assert any(d.get("reasoning_content") for d in deltas), "Missing streamed reasoning"
    assert not any(d.get("content") for d in deltas), deltas
    check_call(next(d["tool_calls"][0] for d in deltas if "tool_calls" in d))
    error = request(404, model="unavailable", tools=tools, tool_choice="auto")
    assert model in json.loads(error)["error"]["message"]
    auto = request(tools=tools, tool_choice="auto")
    assert auto["finish_reason"] == "tool_calls", auto
    check_call(auto["message"]["tool_calls"][0])
    history = messages + [choice["message"], {"role": "tool", "tool_call_id": call["id"], "content": "OK123"}]
    reply = request(tools=tools, messages=history)
    assert "OK123" in reply["message"]["content"], reply
    print("Tool result:", reply["message"]["content"])
    # Requiring a tool by name misses the failure where a file summary
    # is invented without requesting any workspace evidence.
    def function(name, description, key):
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": {key: {"type": "string"}},
                           "required": [key], "additionalProperties": False}}}

    catalog = [function("files_grep", "Find text across files", "query"),
               function("files_list", "List directory entries", "path"),
               function("files_read", "Read a file by path", "path"),
               function("files_write", "Write a file", "path"),
               function("run_shell", "Run a shell command", "command"),
               function("list-tools", "Find more tools", "query"),
               function("call-tool", "Invoke a discovered tool", "name")]
    turns = [{"role": "user", "content": "sumarize the readme in one sentence"}]
    first = request(messages=turns, tools=catalog)
    assert first["finish_reason"] == "tool_calls", first
    read = first["message"]["tool_calls"][0]
    assert read["function"]["name"] == "files_read", read
    assert json.loads(read["function"]["arguments"])["path"].lower().endswith("readme.md"), read
    turns += [first["message"], {"role": "tool", "tool_call_id": read["id"],
              "content": "# Juniper\nJuniper tracks migrating birds using radio tags."}]
    summary = request(messages=turns, tools=catalog, reasoning_effort="low")
    assert "juniper" in (summary["message"]["content"] or "").lower(), summary
    turns += [summary["message"], {"role": "user", "content": "use emojis and a table to output all features"}]
    table = request(messages=turns, tools=catalog, reasoning_effort="low", max_tokens=512)
    assert "radio" in (table["message"]["content"] or "").lower(), table
    plain = dict(messages=[{"role": "user", "content": "Name one color."}], tools=[],
                 reasoning_effort="none", temperature=0.8, top_k=20, seed=42)
    a = request(**plain)
    assert a["message"]["content"] and a == request(**plain)
    request(400, temperature=3)
print(model, "guided tool calls, SSE, truncation and JSON schema passed")
