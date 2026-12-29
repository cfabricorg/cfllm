"""Exercise the CUDA server with the cached gemma4:31b checkpoint."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import time

root = Path(__file__).resolve().parents[1]
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]


def request(path, body=None, status=200):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        client.request("GET" if body is None else "POST", path,
                       None if body is None else json.dumps(body),
                       {"Content-Type": "application/json"})
        response = client.getresponse()
        data = response.read().decode()
        assert response.status == status, (response.status, data)
        return data
    finally:
        client.close()


proc = subprocess.Popen(["./cfllm", "-p", str(port), "--warmup", "etc/gemma4.toml"],
                        cwd=root, env=dict(os.environ, PATH=""))
try:
    for _ in range(3000):
        try:
            assert json.loads(request("/health"))["gateway"] == "ready"
            break
        except ConnectionRefusedError:
            if proc.poll() is not None:
                raise RuntimeError("Server exited. Run ./cfllm pull gemma4:31b first.")
            time.sleep(.1)
    else:
        raise TimeoutError("Server did not start")
    model = json.loads(request("/v1/models"))["data"][0]
    assert model["id"] == "gemma4:31b" and model["max_model_len"] == 8192
    chat = "/v1/chat/completions"
    body = dict(model=model["id"], temperature=0, max_tokens=4,
                messages=[dict(role="user", content="What is 2+2? Answer with one digit.")])
    request(chat, dict(body, max_tokens=8192), 400)
    request(chat, dict(body, model="other"), 400)
    request(chat, dict(body, temperature=3), 400)
    sampled = json.loads(request(chat, dict(body, temperature=0.1, seed=42, top_k=16, top_p=0.95)))
    assert sampled["choices"][0]["message"]["content"].strip() == "4", sampled
    # Exercise multiple target draws, a partial tile and a rewind.
    seq = dict(body, messages=[dict(role="user", content="Count from 1 to 25, one number per line.")],
               max_tokens=11, temperature=0.6, seed=13, top_k=16, top_p=0.9)
    first = json.loads(request(chat, seq))
    assert first["usage"]["completion_tokens"] == 11, first
    assert json.loads(request(chat, seq))["choices"] == first["choices"]
    request("/v1/completions", body, 404)
    reply = json.loads(request(chat, body))
    assert reply["model"] == model["id"]
    choice = reply["choices"][0]
    assert choice["message"]["content"].strip() == "4" and choice["finish_reason"] == "stop", reply
    assert reply["usage"]["completion_tokens"] == 1

    messages = [dict(role="system", content="Reply with one word."), *body["messages"],
                choice["message"], dict(role="user", content="What is the capital of France?")]
    raw = request(chat, dict(model=model["id"], messages=messages, max_completion_tokens=6,
                             stream=True, stream_options={"include_usage": True}))
    assert raw.endswith("data: [DONE]\n\n")
    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    assert all(c["model"] == model["id"] for c in chunks)
    answer = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert answer.strip().rstrip(".") == "Paris", raw
    assert chunks[-1]["usage"]["prompt_tokens"] > reply["usage"]["prompt_tokens"]
    repeated = json.loads(request(chat, dict(body, messages=messages, max_tokens=6)))
    assert repeated["choices"][0]["message"]["content"] == answer
    assert repeated["usage"]["prompt_tokens"] == chunks[-1]["usage"]["prompt_tokens"]
    assert 0 < repeated["timings"]["prompt_n"] <= 32 < repeated["usage"]["prompt_tokens"]
    fresh = json.loads(request(chat, body))
    assert fresh["timings"]["prompt_n"] == fresh["usage"]["prompt_tokens"]
    assert fresh["choices"] == reply["choices"]
    print("Gemma 4 CUDA warmup, chat, history, streaming and request validation passed")
finally:
    proc.terminate()
    proc.wait(timeout=30)
