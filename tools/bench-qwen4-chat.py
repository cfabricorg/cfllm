#!/usr/bin/env python3
"""Compare loopback Qwen4 chat servers one request at a time, including prompt reuse."""
import argparse
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
from statistics import median
import time


def request(port, prompt, temperature, limit, history=None):
    question = dict(role="user", content=prompt)
    body = json.dumps(dict(
        model="qwen4", messages=(history or []) + [question],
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
    text = "".join(content)
    if history is not None:
        history.extend([question, dict(role="assistant", content=text)])
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return (usage["prompt_tokens"], cached, tokens, digest), (
        first-start, end-start, (tokens-1)/(end-first), tokens/(end-start))


def workload(name):
    root = Path(__file__).resolve().parents[1]
    code = ("Write a Python function that merges two sorted lists. Include a docstring "
            "and two tests. Return code only.")
    sky = "Explain why the sky appears blue during the day and red at sunset, in detail."
    if name == "distinct":
        lines = (root / "tests/data/bench-qwen4.jsonl").read_text().splitlines()
        return [("distinct", json.loads(line)["prompt"], 0, 8) for line in lines]
    if name == "retry":
        return [("retry", sky, 0, 8)]
    if name == "followup":
        questions = [
            "Write a Python function to find the first unique element in a list. Include a short example.",
            "Answer with one word. What is the capital of Italy?",
            "Which country is that in?",
            "Explain what a Python dictionary does in one sentence.",
            "What is the worst case lookup time? Please provide an example.",
            "Define amortized complexity.", sky,
            "Return to the first question. Write a solution in Rust.",
        ]
        return [(f"turn{i}", prompt, 0, 8 if i else 48) for i, prompt in enumerate(questions)]
    readme = (root / "README.md").read_text()[:4250]
    return [("code", code, 0, 128), ("sky", sky, 0, 128), ("sampled", code, .6, 96),
            ("document", "Summarize this document in three paragraphs.\n"+readme, 0, 64)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ports", nargs="+", type=int)
    parser.add_argument("--workload", choices=["mixed", "distinct", "retry", "followup"],
                        default="mixed", help="distinct runs the fixture once without a warmup")
    parser.add_argument("--rounds", type=int, help="measured passes (default 3, or 1 for distinct)")
    parser.add_argument("--limit", type=int, help="override the output limit on every prompt")
    args = parser.parse_args()
    distinct = args.workload == "distinct"
    if args.rounds is None:
        args.rounds = 1 if distinct else 3
    if args.rounds < 1 or (args.limit is not None and args.limit < 1):
        parser.error("rounds and limit must be positive")
    cases = workload(args.workload)
    results = {}
    print("round\tcase\tport\tprompt\tcached\toutput\tsha256\tfirst_s\ttotal_s\tdecode_tok/s\toutput_tok/s")
    for number in range(args.rounds + (0 if distinct else 1)):
        histories = {port: [] for port in args.ports} if args.workload == "followup" else {}
        for i, (name, prompt, temperature, limit) in enumerate(cases):
            trial = number * len(cases) + i if distinct else number
            # For an even fixture, the global trial number alone always
            # sends a given question to the same server first.
            reverse = number + i if distinct or args.workload == "followup" else number
            for port in (args.ports[::-1] if reverse % 2 else args.ports):
                usage, times = request(port, prompt, temperature, args.limit or limit, histories.get(port))
                print(trial, name, port, *usage, *(f"{v:.4f}" for v in times), sep="\t", flush=True)
                if distinct or number:
                    results.setdefault((name, port), []).append(times)
    for (name, port), rows in results.items():
        print("median", name, port, "-", "-", "-", "-",
              *(f"{median(col):.4f}" for col in zip(*rows)), sep="\t")


if __name__ == "__main__":
    main()
