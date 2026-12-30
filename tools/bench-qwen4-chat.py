#!/usr/bin/env python3
"""Compare loopback Qwen4 chat servers one request at a time, including prompt reuse."""
import argparse
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
from statistics import median
import time


def request(port, prompt, temperature, limit):
    body = json.dumps(dict(
        model="qwen4", messages=[dict(role="user", content=prompt)],
        temperature=temperature, top_k=20, top_p=.95, seed=42, max_tokens=limit,
        stream=True, stream_options=dict(include_usage=True),
        chat_template_kwargs=dict(enable_thinking=False)))
    connection = HTTPConnection("127.0.0.1", port, timeout=300)
    content = []
    first = usage = None
    try:
        start = time.perf_counter()
        connection.request("POST", "/v1/chat/completions", body,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"port {port} returned HTTP {response.status} {response.read()!r}")
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                delta = choice["delta"]
                for key in ("reasoning_content", "reasoning", "content"):
                    if delta.get(key):
                        first = first or time.perf_counter()
                        content.append(delta[key])
        else:
            raise RuntimeError(f"incomplete stream on port {port}")
        end = time.perf_counter()
    finally:
        connection.close()
    if not first or not usage:
        raise RuntimeError(f"missing content or usage on port {port}")
    tokens = usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", "-")
    digest = hashlib.sha256("".join(content).encode()).hexdigest()[:12]
    return (usage["prompt_tokens"], cached, tokens, digest), (
        first-start, end-start, (tokens-1)/(end-first), tokens/(end-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ports", nargs="+", type=int)
    parser.add_argument("--rounds", type=int, default=3, help="measured rounds after warmup")
    parser.add_argument("--limit", type=int, help="override the output limit on every prompt")
    args = parser.parse_args()
    if args.rounds < 1 or (args.limit is not None and args.limit < 1):
        parser.error("rounds and limit must be positive")
    code = ("Write a Python function that merges two sorted lists. Include a docstring "
            "and two tests. Return code only.")
    sky = "Explain why the sky appears blue during the day and red at sunset, in detail."
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()[:4250]
    cases = [("code", code, 0, 128), ("sky", sky, 0, 128), ("sampled", code, .6, 96),
             ("document", "Summarize this document in three paragraphs.\n"+readme, 0, 64)]
    results = {}
    print("round\tcase\tport\tprompt\tcached\toutput\tsha256\tfirst_s\ttotal_s\tdecode_tok/s\toutput_tok/s")
    for number in range(args.rounds+1):
        for name, prompt, temperature, limit in cases:
            for port in (args.ports[::-1] if number % 2 else args.ports):
                usage, times = request(port, prompt, temperature, args.limit or limit)
                print(number, name, port, *usage, *(f"{v:.4f}" for v in times), sep="\t", flush=True)
                if number:
                    results.setdefault((name, port), []).append(times)
    for (name, port), rows in results.items():
        print("median", name, port, "-", "-", "-", "-",
              *(f"{median(col):.4f}" for col in zip(*rows)), sep="\t")


if __name__ == "__main__":
    main()
