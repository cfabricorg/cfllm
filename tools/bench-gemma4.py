"""Measure one stream on a local Gemma 4 server, including a real tool request."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
from statistics import median
import time

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=8181)
parser.add_argument("--repeat", type=int, default=3)
parser.add_argument("--openai-model", metavar="ID",
                    help="Measure end-to-end speed using standard OpenAI usage counts on localhost")
args = parser.parse_args()
if args.repeat < 1 or not 1 <= args.port <= 65535:
    parser.error("Use a positive repeat count and a valid port")


def prompt(text):
    return {"messages": [{"role": "user", "content": text}]}


checklist = "\n".join(f"{n}. Inspect item {n} for transport damage and record the result "
                      "in the warehouse inventory." for n in range(1, 16))
cases = [
    ("code", 48, prompt("Write a Python function to sort a list using insertion sort. Code only.")),
    ("tool", 32, json.loads((root / "tests/data/gemma4-weather.json").read_text())),
    ("prose", 32, prompt("What causes rain? Give a three sentence explanation.")),
    ("copy", 158, prompt("Repeat this list verbatim, exactly as written, without an introduction.\n\n"
                          + checklist)),
]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def measure(name, limit, body):
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=600)
    request = dict(body, model=args.openai_model or "gemma4:31b", max_tokens=limit, temperature=0)
    try:
        start = time.monotonic()
        client.request("POST", "/v1/chat/completions", json.dumps(request),
                       {"Content-Type": "application/json"})
        response = client.getresponse()
        data = response.read()
        elapsed = time.monotonic() - start
        if response.status != 200:
            raise RuntimeError(f"{name} returned HTTP {response.status} {data[:512]!r}")
    finally:
        client.close()
    reply = json.loads(data)
    msg = reply["choices"][0]["message"]
    answer = msg.get("content")
    if name == "tool":
        calls = msg.get("tool_calls", [])
        if len(calls) != 1:
            raise ValueError(f"Expected one weather call, got {msg}")
        fn = calls[0]["function"]
        arguments = json.loads(fn["arguments"])
        if fn["name"] != "weather" or arguments != {"city": "Paris"}:
            raise ValueError(f"Unexpected tool call {calls}")
        answer = [fn["name"], arguments]
    elif not answer or (name == "copy" and not checklist.startswith(answer)):
        raise ValueError(f"Unexpected {name} response {msg}")
    if args.openai_model:
        # Compare answers independently of generated call IDs and JSON spacing.
        count = reply.get("usage", {}).get("completion_tokens")
        if type(count) is not int or count < 1:
            raise ValueError(f"Missing or invalid usage.completion_tokens for {name}")
        if name == "copy" and count != limit:
            raise ValueError(f"Short copy response of {count} tokens")
        return count, None, count / elapsed, elapsed, fingerprint(answer)

    timing = reply["timings"]
    if name == "copy" and timing["predicted_n"] != limit - 1:
        raise ValueError(f"Short copy response {timing}")
    if timing["predicted_n"] < 1 or timing["predicted_ms"] <= 0:
        raise ValueError(f"No decode timing for {name}")
    return timing["predicted_n"], timing["prompt_ms"], timing["predicted_per_second"], elapsed, fingerprint(msg)


# Alternate workloads to avoid immediately replaying the same cached prompt.
results = {case[0]: [] for case in cases}
for _ in range(args.repeat):
    for case in cases:
        results[case[0]].append(measure(*case))
if args.openai_model:
    print(f"Median of {args.repeat} runs. End-to-end rate includes prompt time and the first token.")
    print("case     output    end-to-end tok/s   total s  answer SHA-256 prefix")
else:
    print(f"Median of {args.repeat} runs. Decode excludes the first token. Total includes the prompt.")
    print("case    decoded   prompt ms    tok/s   total s  message SHA-256 prefix")
for name, runs in results.items():
    count, prompt_ms, speed, total, hashes = zip(*runs)
    rate = (f"{median(speed):20.2f}" if args.openai_model else
            f"{median(prompt_ms):11.1f} {median(speed):8.2f}")
    print(f"{name:6} {median(count):8g} {rate} {median(total):9.2f}  {', '.join(sorted(set(hashes)))}")
