"""Opt-in real Flash profile test. No network beyond localhost."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
proc = subprocess.Popen([root / "cfllm", "-p", str(port), "-j", str(workers), sys.argv[1]])
try:
    def request(method, url, body=None, status=200):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        c.request(method, url, json.dumps(body) if body else None)
        response = c.getresponse()
        data = response.read().decode()
        c.close()
        assert response.status == status, (response.status, data)
        return data

    for _ in range(6000):
        try:
            models = json.loads(request("GET", "/v1/models"))
            break
        except ConnectionRefusedError:
            if proc.poll() is not None:
                raise
            time.sleep(.05)
    assert models["data"][0]["id"] == "flash"
    chat = "/v1/chat/completions"
    body = dict(model="flash", max_tokens=8, temperature=0, enable_thinking=False,
                messages=[dict(role="user", content="What is 2+2? Answer with one digit.")])
    request("POST", chat, dict(body, max_tokens=2000000), 400)
    request("POST", chat, dict(body, model="other"), 404)
    result = json.loads(request("POST", chat, body))
    print(result, flush=True)
    assert result["choices"][0]["message"]["content"].strip() == "4"
    raw = request("POST", chat, dict(body, stream=True, stream_options={"include_usage": True}))
    assert raw.endswith("data: [DONE]\n\n")
    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]).strip() == "4"
    assert chunks[-1]["usage"]["prompt_tokens"] == result["usage"]["prompt_tokens"]
    assert chunks[-1]["timings"]["prompt_n"] <= result["timings"]["prompt_n"]
    if workers == 1:
        assert chunks[-1]["timings"]["prompt_n"] == 0
    sampled = json.loads(request("POST", chat, dict(body, temperature=.1, top_k=2, seed=7)))
    assert sampled["choices"][0]["message"]["content"]
    assert sampled["timings"]["prompt_n"] >= 1
    if workers == 1:
        # Sampling invalidates the greedy prediction. Refill it, then
        # change the completion budget without changing the prompt.
        refill = json.loads(request("POST", chat, body))
        assert refill["timings"]["prompt_n"] >= 1
        repeat = json.loads(request("POST", chat, dict(body, max_tokens=1)))
        assert repeat["timings"]["prompt_n"] == 0
        first_piece = repeat["choices"][0]["message"]["content"]
        assert first_piece and result["choices"][0]["message"]["content"].startswith(first_piece)
        # A verified tile can have several predictions waiting to stream.
        # A shorter repeat must honor the new budget and a fresh cursor.
        prompt = "List the integers from 1 to 50, separated by commas. No other words."
        listing = dict(body, max_tokens=26, messages=[dict(role="user", content=prompt)])
        full = json.loads(request("POST", chat, listing))
        assert full["usage"]["completion_tokens"] == 26
        streamed = request("POST", chat, dict(listing, max_tokens=17, stream=True,
                                              stream_options={"include_usage": True}))
        events = [json.loads(line[6:]) for line in streamed.splitlines() if line.startswith("data: {")]
        prefix = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e["choices"])
        assert events[-1]["usage"]["completion_tokens"] == 17
        assert prefix and full["choices"][0]["message"]["content"].startswith(prefix)
        again = json.loads(request("POST", chat, listing))
        assert again["choices"] == full["choices"]
        # A shorter tail falls back to single-token draws. Its prefix must
        # match the longer call, even when the verifier rejected a guess.
        random_list = dict(listing, temperature=1.15, top_p=.97, top_k=64, seed=6)
        longer = json.loads(request("POST", chat, random_list))
        shorter = json.loads(request("POST", chat, dict(random_list, max_tokens=17)))
        text = shorter["choices"][0]["message"]["content"]
        assert text and longer["choices"][0]["message"]["content"].startswith(text)
    schema = dict(type="object", required=["city"], additionalProperties=False,
                  properties={"city": {"type": "string", "enum": ["Paris"]}})
    task = dict(body, max_tokens=48, messages=[dict(role="user", content="Get weather for Paris.")])
    fmt = dict(type="json_schema", json_schema={"name": "city", "schema": schema})
    structured = json.loads(request("POST", chat, dict(task, response_format=fmt)))
    assert json.loads(structured["choices"][0]["message"]["content"]) == {"city": "Paris"}
    tool = dict(type="function", function=dict(name="weather", parameters=schema))
    choice = dict(type="function", function=dict(name="weather"))
    task.update(tools=[tool], tool_choice=choice)
    reply = json.loads(request("POST", chat, task))["choices"][0]
    assert reply["finish_reason"] == "tool_calls", reply
    call, = reply["message"]["tool_calls"]
    assert call["function"]["name"] == "weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    # Disconnect during prompt processing, then reuse the worker and
    # alternate two different continuations with a shared prompt prefix.
    cancel = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    abandoned = dict(body, messages=[dict(role="user", content=" x" * 80)])
    cancel.request("POST", chat, json.dumps(abandoned))
    time.sleep(.05)
    cancel.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    cancel.close()

    def verify(case):
        addend, sample = case
        prompt = f"What is 2+{addend}? Answer with one digit."
        payload = dict(body, messages=[dict(role="user", content=prompt)])
        if sample:
            payload.update(temperature=.01, top_k=2, seed=7)
        answer = json.loads(request("POST", chat, payload))
        text = answer["choices"][0]["message"]["content"].strip()
        assert text == str(2 + addend), answer

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(verify, [(2, True), (3, True), (3, False), (2, False)]))
    print("Flash chat, streaming, sampling, schemas, tool calls and cancellation passed")
finally:
    proc.terminate()
    proc.wait(timeout=30)
