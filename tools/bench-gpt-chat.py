#!/usr/bin/env python3
"""Measure local GPT-OSS chat latency with checked, non-replayed answers."""
import argparse
import http.client
import json
import time

MODEL = "gpt-oss:20b"


def cases():
    yield "warmup", "Reply with just the word ready.", "ready"
    yield "code", (
        "What does this Python code print? Return only the printed integer.\n"
        "xs = [3, 5, 8, 12, 14]\nprint(sum(x*x for x in xs if x % 2))"
    ), "34"
    yield "extract", (
        "Read this note and return only the incident ID. "
        "On Tuesday the build team closed INC-4172 after rolling back release 5.3."
    ), "INC-4172"
    lookup = (
        "Find the deployment region for service 23. Return just the region name.\n"
        + "\n".join(f"Service {i}: region {['east', 'west', 'north', 'south'][i%4]}."
                    for i in range(40))
    )
    yield "lookup", lookup, "south"
    yield "edit", lookup.replace("Service 23: region south", "Service 23: region west"), "west"


def measure(port, ollama, prompt):
    data = dict(model=MODEL, messages=[dict(role="user", content=prompt)], stream=True)
    if ollama:
        path = "/api/chat"
        data.update(think="low", options=dict(temperature=0, num_predict=512))
    else:
        path = "/v1/chat/completions"
        data.update(temperature=0, reasoning_effort="low", max_tokens=512,
                    stream_options=dict(include_usage=True))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    start = time.monotonic()
    conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read()!r}")
    first = None
    answer = []
    stats = None
    done = False
    for line in response:
        if ollama:
            event = json.loads(line)
            text = event.get("message", {}).get("content", "")
            if event.get("done"):
                done = event.get("done_reason") == "stop"
                stats = dict(prompt=event["prompt_eval_count"], completion=event["eval_count"],
                             prefill_s=round(event["prompt_eval_duration"]/1e9, 3),
                             decode_s=round(event["eval_duration"]/1e9, 3))
        else:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            text = ""
            if event["choices"]:
                choice = event["choices"][0]
                text = choice["delta"].get("content", "")
                done = choice.get("finish_reason") == "stop"
            if event.get("usage"):
                usage = event["usage"]
                details = usage["completion_tokens_details"]
                if details["cached_tokens"]:
                    raise RuntimeError("completion replay")
                stats = dict(prompt=usage["prompt_tokens"], completion=usage["completion_tokens"],
                             cached=usage["prompt_tokens_details"]["cached_tokens"],
                             accepted=details["accepted_prediction_tokens"],
                             rejected=details["rejected_prediction_tokens"],
                             prefill_s=round(event["timings"]["prompt_ms"]/1000, 3),
                             decode_s=round(event["timings"]["predicted_ms"]/1000, 3))
        if text:
            if first is None and text.strip():
                first = time.monotonic()-start
            answer.append(text)
    elapsed = time.monotonic()-start
    conn.close()
    if not done or first is None or not stats:
        raise RuntimeError("incomplete response")
    return "".join(answer).strip(), dict(first_s=round(first, 3), total_s=round(elapsed, 3), **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", choices=["cfllm", "ollama"])
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    ollama = args.server == "ollama"
    for name, prompt, expected in cases():
        answer, stats = measure(args.port or (11434 if ollama else 8184), ollama, prompt)
        if answer.casefold() != expected.casefold():
            raise SystemExit(f"{name}: expected {expected!r}, got {answer!r}")
        print(json.dumps(dict(server=args.server, case=name, **stats)), flush=True)


if __name__ == "__main__":
    main()
