#!/usr/bin/env python3
"""Compare warm local coding turns with a fixed conversation history."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import tempfile
import time

from cfllm_local import free_port, process, request, response, root as ROOT
CODING = runpy.run_path(str(ROOT / "tools/bench-pmai.py"))["CODING"]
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


def visible_reply(response, ollama, start):
    # The first reasoning event can precede visible text by many seconds.
    chunks = []
    first = finish = stats = None
    complete = False
    for line in response:
        if ollama:
            event = json.loads(line)
            text = event.get("message", {}).get("content", "")
            if event.get("done"):
                complete = True
                finish = event["done_reason"]
                stats = dict(output=event["eval_count"], decode_s=event["eval_duration"]/1e9,
                             prompt=event.get("prompt_eval_count"), prefill_s=event.get("prompt_eval_duration", 0)/1e9)
        else:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                complete = True
                break
            event = json.loads(line[6:])
            text = ""
            if event["choices"]:
                choice = event["choices"][0]
                text = choice["delta"].get("content", "")
                finish = choice.get("finish_reason") or finish
            if event.get("usage"):
                stats = cf_stats(event)
        if text:
            if first is None and text.strip():
                first = time.monotonic() - start
            chunks.append(text)
    if not complete or first is None or not finish or not stats:
        raise RuntimeError("no complete visible response, check the token limit")
    return "".join(chunks), dict(first_s=first, finish=finish, **stats)


def stream(port, path, body, start):
    with response(port, path, body, timeout=240, headers={"Accept": "*/*"}) as reply:
        if reply.status != 200:
            raise RuntimeError(f"{path} returned {reply.status}: {reply.read(200)!r}")
        return visible_reply(reply, path == "/api/chat", start)


def harmony(messages):
    parts = []
    for msg in messages:
        role = msg["role"]
        channel = "<|channel|>final" if role == "assistant" else ""
        parts.append(f"<|start|>{role}{channel}<|message|>{msg['content']}<|end|>")
    return "".join(parts) + "<|start|>assistant<|channel|>final<|message|>"


def cf_stats(result):
    usage = result["usage"]
    details = usage["completion_tokens_details"]
    if details["cached_tokens"]:
        raise RuntimeError("completion replay")
    return dict(output=usage["completion_tokens"], decode_s=result["timings"]["predicted_ms"]/1000,
                prompt=usage.get("prompt_tokens"), prefill_s=result["timings"].get("prompt_ms", 0)/1000,
                accepted=details["accepted_prediction_tokens"], rejected=details["rejected_prediction_tokens"],
                reasoning=details["reasoning_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"])


def turn(engine, port, args, messages):
    start = time.monotonic()
    if args.effort != "off":
        body = dict(model=MODEL, messages=messages, stream=True)
        if engine == "ollama":
            body.update(think=args.effort, options=dict(temperature=0, num_predict=args.tokens))
            if not args.check:
                body["options"]["num_ctx"] = 65536
            text, stats = stream(port, "/api/chat", body, start)
        else:
            body.update(temperature=0, reasoning_effort=args.effort, max_tokens=args.tokens,
                        stream_options=dict(include_usage=True))
            text, stats = stream(port, "/v1/chat/completions", body, start)
    elif engine == "ollama":
        result = request(port, "/api/generate", dict(
            model=MODEL, prompt=harmony(messages), raw=True, stream=False, keep_alive="5m",
            options=dict(temperature=0, num_ctx=65536, num_predict=args.tokens)))
        text = result["response"]
        stats = dict(output=result["eval_count"], decode_s=result["eval_duration"]/1e9,
                     finish=result["done_reason"])
    else:
        result = request(port, "/v1/chat/completions", dict(
            model=MODEL, messages=messages, temperature=0, reasoning_effort="off",
            stream=False, max_tokens=args.tokens))
        choice = result["choices"][0]
        text = choice["message"]["content"]
        stats = dict(finish=choice["finish_reason"], **cf_stats(result))
    if not text.strip() or stats["output"] <= 0:
        raise RuntimeError("empty completion")
    stats.update(wall_s=time.monotonic()-start, sha256=hashlib.sha256(text.encode()).hexdigest())
    return text, stats


@contextlib.contextmanager
def serving(engine, args):
    if request(11434, "/api/ps")["models"]:
        raise RuntimeError("Run with no models resident in Ollama")
    if engine == "ollama":
        with (Path(tempfile.gettempdir()) / "cfllm-metal.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield 11434
            finally:
                request(11434, "/api/generate", dict(model=MODEL, keep_alive=0))
        return
    port = free_port(args.port)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CFLLM_")}
    env["CFLLM_METAL_BENCH"] = "1"
    if engine == "greedy":
        env["CFLLM_GPT_NO_DRAFT"] = "1"
    if args.trace and engine == "adaptive":
        env["CFLLM_METAL_TRACE"] = "1"
    cmd = ["./cfllm", "--metal", "--warmup", "-q", "-c", "65536", "-p", str(port), "etc/gptoss.toml"]
    with process(cmd, port, timeout=120, env=env, stdout=subprocess.DEVNULL):
        request(port, "/v1/models")
        yield port


def summarize(trial, engine, rows):
    wall = sum(r["wall_s"] for r in rows)
    decode = sum(r["decode_s"] for r in rows)
    tokens = sum(r["output"] for r in rows)
    matches = sum(r["match"] for r in rows)
    latency = ""
    if "first_s" in rows[0]:
        first = statistics.median(r["first_s"] for r in rows)
        latency = f", median first visible {first:.3f}s"
    print(f"Round {trial+1} {engine}: {matches}/{len(rows)} matched, {tokens} tokens, "
          f"{wall:.3f}s wall, {tokens/wall:.2f} tok/s including prefill, "
          f"{decode:.3f}s reported decode{latency}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=["cfllm", "ollama"], help="Check five answers on a running server")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--turns", type=int, default=len(CODING))
    parser.add_argument("--effort", choices=("off", "low", "medium", "high"), default="off")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--trace", action="store_true", help="Log adaptive Metal and verification timings to stderr")
    args = parser.parse_args()
    if args.check:
        port = args.port or (11434 if args.check == "ollama" else 8184)
        if not 1 <= port <= 65535:
            parser.error("invalid port")
        args.tokens, args.effort = 512, "low"
        for name, prompt, expected in cases():
            text, stats = turn(args.check, port, args, [dict(role="user", content=prompt)])
            if stats["finish"] != "stop" or text.strip().casefold() != expected.casefold():
                raise SystemExit(f"{name}: expected {expected!r}, got {text!r} ({stats['finish']})")
            stats.update(completion=stats.pop("output"), total_s=stats.pop("wall_s"))
            print(json.dumps(dict(server=args.check, case=name, **stats)), flush=True)
        return
    if args.tokens is None:
        args.tokens = 192 if args.effort == "off" else 1536
    if not (1 <= args.turns <= len(CODING) and args.rounds > 0 and
            1 <= args.tokens <= 4096 and 0 <= args.port < 65536 and args.port != 11434):
        parser.error("invalid turns, rounds, tokens or local port")
    reference = []
    for trial in range(args.rounds):
        engines = ("greedy", "adaptive", "ollama")
        for engine in engines if trial % 2 == 0 else reversed(engines):
            messages, rows = [], []
            with serving(engine, args) as port:
                turn(engine, port, args, [dict(role="user", content="Reply with just the word ready.")])
                for i, prompt in enumerate(CODING[:args.turns]):
                    messages.append(dict(role="user", content=prompt))
                    text, stats = turn(engine, port, args, messages)
                    if len(reference) == i:
                        reference.append(text)
                    if engine != "ollama" and text != reference[i]:
                        raise RuntimeError(f"greedy mismatch on turn {i+1}")
                    messages.append(dict(role="assistant", content=reference[i]))
                    rows.append(dict(match=text == reference[i], **stats))
                    print(json.dumps(dict(trial=trial, engine=engine, effort=args.effort, turn=i+1,
                                          **rows[-1])), flush=True)
            summarize(trial, engine, rows)


if __name__ == "__main__":
    main()
