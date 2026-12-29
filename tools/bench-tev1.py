"""Measure streamed one-digit replies from a resident Flash server over loopback."""
import argparse
import json
import os
import sys
from statistics import median
from tempfile import TemporaryFile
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
    return first, total, usage["prompt_tokens"] - cached


def check_sync(log, start, uncached):
    # The worker flushes its stderr diagnostics before sending [DONE].
    # Read with pread so the parent's file offset never races the worker.
    text = os.pread(log.fileno(), os.fstat(log.fileno()).st_size - start, start).decode()
    rows = []
    for line in text.splitlines():
        if line.startswith("Flash Metal "):
            fields = line.split()
            rows.append(dict(op=fields[2], **dict(pair.split("=") for pair in fields[3:])))
    if not rows or any(r["commands"] != "1" or r["waits"] != "1" for r in rows):
        raise RuntimeError(f"Expected a single Metal submission and wait per batch: {rows}")
    prompts = [r for r in rows if r["op"] == "prefill"]
    steps = [r for r in rows if r["op"] == "step"]
    if (sum(int(r["rows"]) for r in prompts) != uncached or
            len(prompts) != (uncached + 23) // 24 or len(steps) != 1 or len(rows) != len(prompts) + 1):
        raise RuntimeError(f"Expected prompt batches and one end-of-turn step: {rows}")
    step = steps[0]
    print(f"  prompt_waits={len(prompts)} step_waits={step['waits']} "
          f"dispatches={step['dispatches']} wall_ms={step['wall_ms']} "
          f"gpu_ms={step['gpu_ms'] if step['timestamps'] == '1' else 'unavailable'} "
          f"pool_waits={step['pool_waits']} pool_locks={step['pool_locks']} "
          f"view_locks={step['view_locks']}")


def benchmark(args, log=None):
    options = {}
    if log:
        options = dict(stderr=log, env=dict(os.environ, CFLLM_METAL_TRACE="1"))
    start = perf_counter()
    with server(*(["--metal"] if log else []), args.profile, **options) as port:
        print(f"Server ready in {perf_counter() - start:.3f}s")
        first, total = [], []
        for n in range(1, 8):
            if log:
                offset = os.fstat(log.fileno()).st_size
            digit, done, uncached = measure(port, n)
            first.append(digit)
            total.append(done)
            if log:
                check_sync(log, offset, uncached)
        print(f"Median first={median(first):.1f}ms total={median(total):.1f}ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", default="etc/tev1.toml")
    parser.add_argument("--check-sync", action="store_true",
                        help="require one Metal wait per prompt batch and decode step")
    args = parser.parse_args()
    if args.check_sync:
        with TemporaryFile() as log:
            try:
                benchmark(args, log)
            except Exception:
                log.seek(0)
                sys.stderr.buffer.write(log.read())
                raise
    else:
        benchmark(args)
