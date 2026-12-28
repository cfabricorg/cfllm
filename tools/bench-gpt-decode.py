#!/usr/bin/env python3
"""Compare warm local coding turns with a fixed conversation history."""
import argparse
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import runpy
import socket
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CODING = runpy.run_path(str(ROOT / "tools/bench-pmai.py"))["CODING"]
MODEL = "gpt-oss:20b"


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
                stats = dict(output=event["eval_count"], decode_s=event["eval_duration"]/1e9)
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


def request(port, path, body=None, start=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        conn.request("GET" if body is None else "POST", path,
                     None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned {response.status}: {response.read(200)!r}")
        if start is not None:
            return visible_reply(response, path == "/api/chat", start)
        return json.loads(response.read())
    finally:
        conn.close()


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
                accepted=details["accepted_prediction_tokens"], rejected=details["rejected_prediction_tokens"],
                reasoning=details["reasoning_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"])


def turn(engine, port, args, messages):
    start = time.monotonic()
    if args.effort != "off":
        body = dict(model=MODEL, messages=messages, stream=True)
        if engine == "ollama":
            body.update(think=args.effort, options=dict(temperature=0, num_ctx=65536, num_predict=args.tokens))
            text, stats = request(11434, "/api/chat", body, start)
        else:
            body.update(temperature=0, reasoning_effort=args.effort, max_tokens=args.tokens,
                        stream_options=dict(include_usage=True))
            text, stats = request(port, "/v1/chat/completions", body, start)
    elif engine == "ollama":
        result = request(11434, "/api/generate", dict(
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
                yield
            finally:
                request(11434, "/api/generate", dict(model=MODEL, keep_alive=0))
        return
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", args.port or 0))
        port = check.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CFLLM_")}
    env["CFLLM_METAL_BENCH"] = "1"
    if engine == "greedy":
        env["CFLLM_GPT_NO_DRAFT"] = "1"
    if args.trace and engine == "adaptive":
        env["CFLLM_METAL_TRACE"] = "1"
    with subprocess.Popen(["./cfllm", "--metal", "--warmup", "-q", "-c", "65536",
                           "-p", str(port), "etc/gptoss.toml"], cwd=ROOT, env=env,
                          stdout=subprocess.DEVNULL) as proc:
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError("CFLLM exited during startup")
                try:
                    request(port, "/v1/models")
                    break
                except ConnectionRefusedError:
                    time.sleep(.1)
            else:
                raise TimeoutError("CFLLM startup")
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)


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
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--turns", type=int, default=len(CODING))
    parser.add_argument("--effort", choices=("off", "low", "medium", "high"), default="off")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--trace", action="store_true", help="Log adaptive Metal and verification timings to stderr")
    args = parser.parse_args()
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
