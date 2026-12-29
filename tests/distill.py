"""Portable teacher data with a loopback chat endpoint and no model weights."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading

root = Path(__file__).resolve().parents[1]
requests = []
weather = json.loads((root/"tests/data/gemma4-weather.json").read_text())


def check_selection(forecast):
    # The first function has a different required key from the teacher's
    # choice. Argument order must follow the selected declaration.
    read = dict(type="function", function=dict(name="read_file", parameters=dict(
        type="object", properties={"path": {"type": "string"}}, required=["path"])))
    tools = [read, *forecast["tools"]]
    prompt = dict(ask("ordered"), tools=tools)
    count = len(requests)
    distill(encode(dict(prompt, tools=[*tools, read])))
    assert len(requests) == count
    for bad in ("wrong", "unknown", "multi"):
        distill(encode(dict(prompt, **ask(bad))))
        assert not target.exists()
    distill(encode(prompt), ok=True)
    label = json.loads(target.read_text())
    assert requests[-1]["tools"] == label["tools"] == tools
    fn = label["messages"][-1]["tool_calls"][0]["function"]
    assert fn["name"] == "weather" and list(fn["arguments"]) == ["city", "unit", "days"]
    # Also exercise two different selected functions in the same trace.
    label["messages"].extend([
        dict(role="tool", tool_call_id="call_1", content="sunny"),
        dict(role="assistant", content="", tool_calls=[dict(
            id="file", type="function", function=dict(name="read_file", arguments=dict(path="a.c")))]),
        dict(role="tool", tool_call_id="file", content="source"),
        dict(role="assistant", content="done")])
    merged = subprocess.check_output([root/"cfllm", "merge", "-"], text=True,
                                     input=encode(label), stderr=subprocess.PIPE)
    turns = subprocess.check_output([root/"cfllm", "prepare", "stories", "-"],
                                    input=merged, text=True)
    first, second, last = [json.loads(row)["messages"] for row in turns.splitlines()]
    assert first[0]["content"].startswith("F:read_file\nF:weather\n")
    assert json.loads(first[1]["content"])["name"] == "weather"
    assert json.loads(second[1]["content"]) == dict(name="read_file", arguments=dict(path="a.c"))
    assert last[1]["content"] == "done"
    target.unlink()


def ask(content):
    return {"messages": [{"role": "user", "content": content}]}


def encode(*rows):
    return "".join(json.dumps(row)+"\n" for row in rows)


class Teacher(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        assert not self.headers.get("Authorization")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        requests.append(body)
        question = body["messages"][-1]["content"]
        message = {"role": "assistant", "content": 'hello\n"world"', "reasoning_content": "private"}
        choice = {"message": message, "finish_reason": "stop"}
        reply = {"choices": [choice]}
        if "tools" in body:
            args = {"city": "Paris"}
            if question == "wrong": args = {"other": "Paris"}
            if question in ("ordered", "extra"):
                args.update(days=3, unit="celsius")
                if question == "extra":
                    args["metadata"] = {"cities": ["a,b", "c"], "ref": None}
            fn = {"name": "weather", "arguments": args if question == "object" else json.dumps(args)}
            call = {"id": "call_1", "type": "function", "function": fn}
            message.update(content=None, tool_calls=[call])
            choice["finish_reason"] = "tool_calls"
            if question == "multi": message["tool_calls"].append(call)
            if question == "invalid": fn["arguments"] = "[1]"
            if question == "duplicate": fn["arguments"] = '{"city":"A","city":"B"}'
            if question == "unknown": fn["name"] = "other"
        if question == "cut": choice["finish_reason"] = "length"
        if question == "blank": message["content"] = "  "
        if question == "error": reply["error"] = {"message": "failed"}
        if question == "user": message["role"] = "user"
        if question == "refusal": message["refusal"] = "cannot"
        if question == "large": message["content"] = "x"*65535
        if question == "many": reply["choices"].append(choice)
        self.send_response(503 if question == "http" else 200)
        self.end_headers()
        raw = json.dumps(reply)
        if question == "repeated":
            raw = raw.replace('"stop"', '"stop","finish_reason":"length"')
        self.wfile.write(b"{" if question == "broken" else raw.encode())


def distill(data, *args, ok=False, source="-"):
    command = [root/"cfllm", "distill", "any/teacher", source, target, "-p", port, "-n", "42", *args]
    p = subprocess.run(command, input=data, capture_output=True, text=True, timeout=15, cwd=work)
    assert (p.returncode == 0) == ok, (p.returncode, p.stdout, p.stderr)
    assert not list(work.glob("pairs.*"))
    return p


with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Teacher) as http:
    port = str(http.server_port)
    work = Path(tmp)
    target = work/"pairs"
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        for args in (("-n", "3"), ("-p", "2"), ("-n",), ("--other", "x")):
            distill(encode(ask("first")), *args)
        for data in ("", "[]", "bad", "one\0two", "x"*65536,
                     encode({"messages": [*ask("x")["messages"], {"role": "assistant", "content": "y"},
                                          *ask("z")["messages"]]})):
            distill(data)
        distill('{"messages":[{"role":"user","content":"ok","content":"not ok"}]}')
        assert not requests
        for bad in ("cut", "blank", "error", "user", "refusal", "large", "many", "http", "broken", "repeated"):
            distill(encode(ask("valid"), ask(bad)))
            assert not target.exists()
        for bad in ("wrong", "multi", "invalid", "duplicate", "unknown"):
            distill(encode(dict(weather, **ask(bad))))
            assert not target.exists()
        chat = {"messages": [{"role": "system", "content": "be brief"}, *ask("hello")["messages"]]}
        rows = [dict(chat, key="ignored"), weather, dict(weather, **ask("object"))]
        p = distill(encode(*rows), ok=True)
        assert json.loads(p.stdout) == {"rows": 3}
        assert requests[-3] == dict(chat, model="any/teacher", temperature=0, max_tokens=42, stream=False)
        assert target.stat().st_mode & 0o777 == 0o600
        data = [json.loads(row) for row in target.read_text().splitlines()]
        assert all(row["stop_at_eos"] for row in data)
        merged = subprocess.check_output([root/"cfllm", "merge", target], text=True, stderr=subprocess.PIPE)
        assert all(json.loads(row)["stop_at_eos"] for row in merged.splitlines())
        assert data[0] == {"stop_at_eos": True, "messages": [*chat["messages"], {"role": "assistant", "content": 'hello\n"world"'}]}
        for row in data[1:]:
            assert json.dumps(row["tools"]) == json.dumps(weather["tools"])
            assert json.dumps(requests[-1]["tools"]) == json.dumps(row["tools"])
            call, = row["messages"][-1]["tool_calls"]
            assert call["function"] == {"name": "weather", "arguments": {"city": "Paris"}}
        assert "private" not in target.read_text()
        subprocess.run([root/"cfllm", "prepare", "stories", target], stdout=subprocess.DEVNULL, check=True)
        before, count = target.read_bytes(), len(requests)
        distill(encode(ask("do not overwrite")))
        assert target.read_bytes() == before and len(requests) == count
        source = work/"prompts"
        source.write_text(encode(ask("from a file")))
        target.unlink()
        distill("", ok=True, source=source)
        assert json.loads(target.read_text())["messages"][0]["content"] == "from a file"
        target.unlink()
        forecast = json.loads((root/"tests/data/gemma4-forecast.json").read_text())
        forecast["tools"][0]["function"]["name"] = "weather"
        check_selection(forecast)
        distill(encode(dict(forecast, **ask("ordered")), dict(forecast, **ask("extra"))), ok=True)
        args = [json.loads(row)["messages"][-1]["tool_calls"][0]["function"]["arguments"]
                for row in target.read_text().splitlines()]
        assert list(args[0]) == ["city", "unit", "days"]
        assert args[1] == dict(args[0], metadata={"cities": ["a,b", "c"], "ref": None})
    finally:
        http.shutdown()
print("Teacher chat distillation, tool arguments, validation and private publication passed")
