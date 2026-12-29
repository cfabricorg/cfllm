"""Measure streamed one-digit replies from a resident Tev1 server over loopback."""
import json
from statistics import median
from time import perf_counter

from cfllm_local import response, server


def measure(port, n):
    prompt = f"What is {n}+2? Answer with one digit."
    body = dict(model="flash", temperature=0, max_tokens=4, stream=True,
                stream_options={"include_usage": True},
                messages=[{"role": "user", "content": prompt}])
    first = usage = None
    answer = ""
    start = perf_counter()
    with response(port, "/v1/chat/completions", body) as reply:
        if reply.status != 200:
            raise RuntimeError(reply.read())
        for line in reply:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                answer += choice["delta"].get("content") or ""
                if first is None and answer.strip():
                    first = (perf_counter() - start) * 1000
        else:
            raise RuntimeError("Incomplete event stream")
    total = (perf_counter() - start) * 1000
    if answer.strip() != str(n + 2) or not usage:
        raise RuntimeError((prompt, answer, usage))
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    print(f"{n}+2={answer.strip()}  prompt={usage['prompt_tokens']} cached={cached} "
          f"generated={usage['completion_tokens']} first={first:.1f}ms total={total:.1f}ms")
    return first, total


if __name__ == "__main__":
    start = perf_counter()
    with server("etc/tev1.toml") as port:
        print(f"Server ready in {perf_counter() - start:.3f}s")
        first, total = zip(*(measure(port, n) for n in range(1, 8)))
        print(f"Median first={median(first):.1f}ms total={median(total):.1f}ms")
