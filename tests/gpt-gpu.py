"""One real GPT-OSS 20B checkpoint, both response modes, no upstream."""
import json
import sys
from support import events, request, server

device = sys.argv[1]
assert device in ("--cuda", "--hip")
# The default profile must find a usable GPU without a device flag.
with server("etc/gptoss.toml") as port:
    model = json.loads(request(port, "/v1/models"))["data"][0]
    assert model["id"] == "gpt-oss:20b" and model["max_model_len"] == 131072

with server(device, "-c", "2048", "etc/gptoss.toml") as port:
    models = json.loads(request(port, "/v1/models"))["data"]
    assert models[0]["id"] == "gpt-oss:20b" and models[0]["max_model_len"] == 2048
    data = dict(model="gpt-oss:20b", messages=[dict(role="user", content="What is 2+2? Answer with one digit.")],
                max_tokens=4, temperature=0, reasoning_effort="none")
    request(port, "/v1/chat/completions", json.dumps(dict(data, max_tokens=2048)), 400)
    result = json.loads(request(port, "/v1/chat/completions", json.dumps(data)))
    assert result["choices"][0]["message"]["content"].strip() == "4", result
    assert result["usage"]["prompt_tokens"] > 0
    data["stream"] = True
    raw = request(port, "/v1/chat/completions", json.dumps(data))
    answer = "".join(c["choices"][0]["delta"].get("content", "") for c in events(raw))
    assert answer.strip() == "4", raw
    print(f"GPT-OSS 20B chat and streaming passed ({device})")
