"""Opt-in end-to-end test against the actual SC117 pack, without an upstream."""
import json
from pathlib import Path
import sys
from support import binary, events, free_port, process, request

model = "inkling-2-mini-sq-15-abliterated"
port = free_port()
cmd = [binary, "inkling", sys.argv[1], "--context", "128", "--port", str(port), Path(sys.argv[2]).resolve()]
with process(cmd, port):
    assert json.loads(request(port, "/v1/models"))["data"][0]["id"] == model
    prompt = dict(model=model, prompt="The capital of France is", max_tokens=2)
    request(port, "/v1/completions", dict(prompt, temperature=1), 400)
    result = json.loads(request(port, "/v1/completions", prompt))
    text = result["choices"][0]["text"]
    print(text, result["timings"], flush=True)
    assert "Paris" in text, result
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    stream = events(request(port, "/v1/completions",
                            dict(prompt, stream=True, stream_options={"include_usage": True})))
    assert stream[-1]["timings"]["prompt_n"] == 1
    assert stream[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == result["usage"]["prompt_tokens"] - 1
    assert text == "".join(c["choices"][0]["text"] for c in stream if c["choices"])
    chat = dict(model=model, messages=[dict(role="user", content="What is 2+2? Reply with one digit.")],
                max_tokens=12, reasoning_effort="none")
    result = json.loads(request(port, "/v1/chat/completions", chat))
    print(result, flush=True)
    assert "4" in result["choices"][0]["message"]["content"]
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    extended = dict(chat, messages=chat["messages"] + [result["choices"][0]["message"],
                    dict(role="user", content="Repeat it.")], max_tokens=3)
    warm = json.loads(request(port, "/v1/chat/completions", extended))
    assert warm["usage"]["prompt_tokens_details"]["cached_tokens"] == result["usage"]["prompt_tokens"] - 1
    request(port, "/v1/completions", prompt)
    cold = json.loads(request(port, "/v1/chat/completions", extended))
    assert cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert warm["choices"] == cold["choices"]
