"""One real GPT-OSS 20B checkpoint, both response modes, no upstream."""
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
device = sys.argv[1]
assert device in ("--cuda", "--hip")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
proc = subprocess.Popen([root/"cfllm", device, "-c", "2048", "-p", str(port),
                         root/"etc/gptoss.toml"])
try:
    def request(method, path, body=None, expected=200):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        try:
            client.request(method, "/v1/"+path, body, {"Content-Type": "application/json"})
            response = client.getresponse()
            raw = response.read().decode()
            assert response.status == expected, (response.status, raw)
            return raw
        finally:
            client.close()

    for _ in range(1200):
        try:
            models = json.loads(request("GET", "models"))["data"]
            break
        except ConnectionRefusedError:
            if proc.poll() is not None:
                raise
            time.sleep(.1)
    else:
        raise TimeoutError("Server did not start")
    assert models[0]["id"] == "gpt-oss:20b" and models[0]["max_model_len"] == 2048
    data = dict(model="gpt-oss:20b", messages=[dict(role="user", content="What is 2+2? Answer with one digit.")],
                max_tokens=4, temperature=0, reasoning_effort="none")
    request("POST", "chat/completions", json.dumps(dict(data, max_tokens=2048)), 400)
    result = json.loads(request("POST", "chat/completions", json.dumps(data)))
    assert result["choices"][0]["message"]["content"].strip() == "4", result
    assert result["usage"]["prompt_tokens"] > 0
    data["stream"] = True
    raw = request("POST", "chat/completions", json.dumps(data))
    chunks = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
    assert chunks.pop() == "[DONE]"
    answer = "".join(json.loads(chunk)["choices"][0]["delta"].get("content", "") for chunk in chunks)
    assert answer.strip() == "4", raw
    print(f"GPT-OSS 20B chat and streaming passed ({device})")
finally:
    proc.terminate()
    proc.wait(timeout=10)
