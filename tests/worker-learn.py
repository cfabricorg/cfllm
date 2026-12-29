"""Optional real-weight checks for private GPT-OSS, Qwen4 and Flash workers."""
import argparse
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("profile", type=Path)
parser.add_argument("--device", choices=("cpu", "cuda", "hip"), default="cuda")
parser.add_argument("--tensor-cores", action="store_true")
args = parser.parse_args()
env = dict(os.environ, CFLLM_DRAFT_TRACE="1")
for key in ("CFLLM_NO_DRAFT", "CFLLM_FLASH_NO_DRAFT"):
    env.pop(key, None)


def request(body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        if body is None:
            conn.request("GET", "/v1/models")
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json"})
        response = conn.getresponse()
        text = response.read()
        assert response.status == 200, text
        return json.loads(text)
    finally:
        conn.close()


def complete(prompt, limit=40, sampled=False):
    data = dict(model=model, messages=[dict(role="user", content=prompt)],
                max_tokens=limit, temperature=0)
    if "gpt" in model:
        data["reasoning_effort"] = "none"
    else:
        data["enable_thinking"] = False
    if sampled:
        data.update(temperature=.1, top_k=2, seed=7)
    offset = log.stat().st_size
    result = request(data)
    trace = log.read_bytes()[offset:]
    choice, = result["choices"]
    assert result["usage"]["completion_tokens"] <= limit, result
    assert choice["finish_reason"] == ("length" if limit < 20 else "stop"), result
    return choice["message"]["content"], b"source=learned" in trace


@contextmanager
def serve(*flags):
    global log, model, port
    log = Path(tmp)/"worker.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [root/"cfllm", "--"+args.device, *flags, "-c", "2048", "-p", str(port), "-j", "1"]
    if args.tensor_cores:
        command.append("--tensor-cores")
    with log.open("wb") as error, subprocess.Popen([*command, args.profile.resolve()],
                                                     cwd=root, env=env, stderr=error) as proc:
        try:
            until = time.monotonic()+300
            while proc.poll() is None and time.monotonic() < until:
                try:
                    model = request()["data"][0]["id"]
                    break
                except ConnectionRefusedError:
                    time.sleep(.05)
            else:
                raise RuntimeError(log.read_text())
            yield
        finally:
            proc.terminate()


with tempfile.TemporaryDirectory() as tmp:
    with serve("--learn"):
        prompt = "List the first ten positive integers separated by commas and spaces. No other words."
        # A truncated reply must leave a fresh worker empty.
        short, learned = complete(prompt, limit=10)
        assert short and not learned
        first, learned = complete(prompt)
        assert not learned and first.startswith(short), (first, short)
        assert complete(prompt) == (first, True), log.read_text()
        assert not complete(prompt, limit=10, sampled=True)[1]
        changed = prompt.replace("positive", "even positive")
        second, _ = complete(changed)
        assert second and second != first, second
        assert complete(changed) == (second, True), log.read_text()
        print(model, "learned verified replies, skipped truncated and sampled requests")
    # Import an intentionally wrong final answer. The worker must use
    # a draft on its first request and replace the mistake itself.
    labels = Path(tmp)/"seed.jsonl"
    row = dict(messages=[dict(role="user", content=prompt),
                         dict(role="assistant", content=first.rstrip()+"00")])
    data = json.dumps(row)+"\n"
    if "qwen4" in model.lower():
        weather = json.loads((root/"tests/data/gemma4-weather.json").read_text())
        tool = dict(id="call_1", type="function",
                    function=dict(name="weather", arguments=dict(city="Paris")))
        data += json.dumps(dict(tools=weather["tools"], messages=[
            *weather["messages"], dict(role="assistant", content="", tool_calls=[tool])]))+"\n"
    labels.write_text(data)
    with serve("--learn-from", labels):
        assert complete(prompt) == (first, True), log.read_text()
        assert not complete(prompt, limit=10, sampled=True)[1]
        if "qwen4" in model.lower():
            offset = log.stat().st_size
            response = request(dict(**weather, model=model, max_tokens=60,
                                    temperature=0, enable_thinking=False))
            choice, = response["choices"]
            assert choice["finish_reason"] == "tool_calls", choice
            call, = choice["message"]["tool_calls"]
            assert call["function"]["name"] == "weather"
            assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
            assert b"source=learned" in log.read_bytes()[offset:], log.read_text()
        assert labels.read_text() == data
        print(model, "verified a frozen example on the first request")
