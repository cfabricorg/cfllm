"""Opt-in end-to-end test against the actual SC117 pack, without an upstream."""
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
model = "inkling-2-mini-sq-15-abliterated"
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]


def request(path, data=None, status=200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST" if data else "GET", "/v1/"+path,
                     json.dumps(dict(model=model, **data)) if data else None)
        response = conn.getresponse()
        raw = response.read()
        assert response.status == status, raw
        return raw
    finally:
        conn.close()


cmd = [root/"cfllm", "inkling", sys.argv[1], "--context", "128", "--port", str(port), sys.argv[2]]
proc = subprocess.Popen(cmd)
try:
    for _ in range(1200):
        assert proc.poll() is None
        try:
            info = json.loads(request("models"))
            assert info["data"][0]["id"] == model
            break
        except ConnectionRefusedError:
            time.sleep(.1)
    else:
        raise RuntimeError("model did not start")
    prompt = dict(prompt="The capital of France is", max_tokens=2)
    request("completions", dict(prompt, temperature=1), 400)
    result = json.loads(request("completions", prompt))
    text = result["choices"][0]["text"]
    print(text, result["timings"], flush=True)
    assert "Paris" in text, result
    stream = request("completions", dict(prompt, stream=True)).decode().splitlines()
    assert "data: [DONE]" in stream
    assert text == "".join(json.loads(line[6:])["choices"][0]["text"]
                           for line in stream if line.startswith("data: {"))
    chat = dict(messages=[dict(role="user", content="What is 2+2? Reply with one digit.")],
                max_tokens=12, reasoning_effort="none")
    result = json.loads(request("chat/completions", chat))
    print(result, flush=True)
    assert "4" in result["choices"][0]["message"]["content"]
finally:
    proc.terminate()
    proc.wait()
