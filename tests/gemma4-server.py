"""Exercise the CUDA or Metal server with the cached gemma4:31b checkpoint."""
import json
import os
import sys
from functools import partial
from support import cli, events, request as http, root, server

metal = sys.argv[1:] == ["--metal"]
device = "--metal" if metal else "--cuda"
with server(device, "--warmup", "etc/gemma4.toml", env=dict(os.environ, PATH="")) as port:
    request = partial(http, port)
    assert json.loads(request("/health"))["gateway"] == "ready"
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
    again = json.loads(request(chat, seq))
    assert again["choices"] == first["choices"]
    if metal:
        # Resume inside the final partial prompt tile, even when sampling.
        assert again["timings"]["prompt_n"] == 1
        assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == first["usage"]["prompt_tokens"] - 1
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
    chunks = events(raw)
    assert all(c["model"] == model["id"] for c in chunks)
    answer = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert answer.strip().rstrip(".") == "Paris", raw
    assert chunks[-1]["usage"]["prompt_tokens"] > reply["usage"]["prompt_tokens"]
    repeated = json.loads(request(chat, dict(body, messages=messages, max_tokens=6)))
    assert repeated["choices"][0]["message"]["content"] == answer
    assert repeated["usage"]["prompt_tokens"] == chunks[-1]["usage"]["prompt_tokens"]
    assert 0 < repeated["timings"]["prompt_n"] <= 32 < repeated["usage"]["prompt_tokens"]
    fresh = json.loads(request(chat, body))
    # The short user prompt shares only the template with the prior chat.
    assert fresh["timings"]["prompt_n"] > fresh["usage"]["prompt_tokens"] // 2
    repeated = json.loads(request(chat, body))
    assert repeated["timings"]["prompt_n"] == (1 if metal else 2)
    assert repeated["choices"] == fresh["choices"]
    assert fresh["choices"] == reply["choices"]
    if metal:
        # Only the four template tokens match. The 15 remaining tokens
        # exercise a padded final eight-token tile on the prompt path.
        short = dict(body, messages=[dict(role="user", content="Explain how a compiler works.")])
        initial = json.loads(request(chat, short))
        assert initial["timings"]["prompt_n"] == 15
        resumed = json.loads(request(chat, short))
        assert resumed["timings"]["prompt_n"] == 1
        assert resumed["choices"] == initial["choices"]
    print(f"Gemma 4 {device} warmup, chat, history, streaming and request validation passed")

# Release the server's target model before loading the optional assistant.
if metal and (root/"build/models/gemma4-31b-assistant.safetensors").is_file():
    args = ("-n", "40", "run", "gemma4:31b", "Explain how a compiler works.")
    plain = cli(device, "--no-mtp", *args, timeout=120, env=dict(os.environ, CFLLM_NO_DRAFT="1"))
    draft = cli(device, "--mtp", *args, timeout=120,
                env=dict(os.environ, CFLLM_NO_DRAFT="0", CFLLM_G4_TRACE="1"))
    assert "source=mtp proposed=3" in draft.stderr, draft.stderr
    assert draft.stdout == plain.stdout and plain.stdout.strip(), (plain.stdout, draft.stdout)
    print("Gemma 4 Metal verification matches greedy single-token decoding")
