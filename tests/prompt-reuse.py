"""Check prefix reuse on a resident native model without sending a session ID."""
import json
import sys
from support import events, request, server

with server(*sys.argv[1:]) as port:
    model = json.loads(request(port, "/v1/models"))["data"][0]["id"]

    def run(prompt, stream=False, **options):
        chat = isinstance(prompt, list)
        body = dict(model=model, temperature=0, max_tokens=5, **options)
        if chat:
            body.update(messages=prompt)
            if model == "flash":
                body.update(enable_thinking=False)
        else:
            body.update(prompt=prompt)
        if stream:
            body.update(stream=True, stream_options={"include_usage": True})
        path = "/v1/chat/completions" if chat else "/v1/completions"
        raw = request(port, path, body)
        if stream:
            chunks = events(raw)
            reply = chunks[-1]
            choices = [c["choices"][0] for c in chunks if c["choices"]]
            text = "".join(c["delta"].get("content", "") if chat else c["text"] for c in choices)
        else:
            reply = json.loads(raw)
            choice = reply["choices"][0]
            text = choice["message"]["content"] if chat else choice["text"]
        usage = reply["usage"]
        n = usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        timings = reply["timings"]
        print(model, n, cached, timings["prompt_ms"], repr(text), flush=True)
        assert 0 <= cached <= n and timings["prompt_n"] == n - cached
        return text, n, cached

    if model == "flash":
        prompt = "The capital of France is"
        text, n, first = run(prompt)
        assert first == 0 and text
        again, _, repeat = run(prompt, stream=True)
        assert again == text and repeat >= n - 1
        extended = prompt + " Paris and the capital of Italy is"
        warm, _, reused = run(extended)
        assert reused >= n - 1
        run("Zero.")
        cold, _, reset = run(extended)
        assert cold == warm and reset < reused
    chat = [dict(role="user", content="What is 2+2? Answer with one digit.")]
    answer, n, _ = run(chat)
    again, _, repeat = run(chat, stream=True)
    assert again == answer and repeat >= n - 5
    longer = chat + [dict(role="assistant", content=answer), dict(role="user", content="Repeat it.")]
    warm, _, reused = run(longer)
    assert reused > n // 2
    run([dict(role="user", content="Zero.")])
    cold, _, reset = run(longer)
    assert cold == warm and reset < reused
