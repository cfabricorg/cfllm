#!/usr/bin/env python3
"""Time a fresh conversation using pmai's own request stats."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


PROMPTS = (
    "Describe how a compiler optimizes loops in about 60 words.",
    "Give one short example in C, using an array of 32 floats.",
    "Explain in 50 words when that optimization could make a program slower.",
)

CODING = (
    "Write a C function scale(float *x, size_t n, float k) that multiplies each element in place. Code only.",
    "Give two short assert-based tests for scale, including n=0. Code only.",
    "What happens if k is NaN? Answer in one sentence.",
    "Write a separate scale_into function taking a destination and a const source. Assume disjoint arrays. Code only.",
    "Explain in 30 words why restricting the pointers could help vectorization.",
    "Add restrict to the declaration only. Return one line of C.",
    "If dst == src, which of our two functions should the caller use and why? One sentence.",
    "Give a short example calling that function to halve an array of four floats.",
    "Write the equivalent of the original in-place function in Chapel. Code only.",
    "How would you parallelize that Chapel loop? Show only the changed loop.",
    "Can two iterations update the same element here? Explain in at most 30 words.",
    "Return the original C implementation of scale unchanged, followed by one test. Code only.",
)


def run(args, root):
    # pmai inserts its working directory into the system prompt. Keep it
    # stable across runs while isolating session data in a new home.
    project = Path(__file__).resolve().parents[1] / "build" / "pmai-bench-project"
    project.mkdir(parents=True, exist_ok=True)
    home = root / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("PMAI_")}
    env.update(PMAI_HOME=str(home), PMAI_STATE=str(root / "state"),
               PMAI_HISTORY=str(root / "history"), OPENAI_API_KEY="local",
               NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
    command = [
        "pmai", "--no-tools", "--provider", args.provider,
        "--base-url", f"http://127.0.0.1:{args.port}/v1", "--model", args.model,
        "--effort", args.effort, "--system", "Give concise and accurate answers.",
    ]
    if args.thinking_budget is not None:
        command.extend(["--thinking-budget", str(args.thinking_budget)])
    if args.effort_model:
        command.extend(["--effort-model", args.effort_model])
    automatic = args.effort.lower() in ("auto", "automatic") and args.thinking_budget != 0
    expected_calls = (1, 2) if automatic and args.effort_model != "local" else (1,)
    previous = {}
    writer = csv.writer(sys.stdout)
    coding = args.suite == "coding"
    writer.writerow(["turn", "input", "cached", "output", "reasoning", "first_s",
                     "wall_s", "wall_tok_s", "pmai_tok_s", "decode_tok_s", "estimated"]
                    + (["reply_bytes", "reply_sha256"] if coding else [])
                    + (["selector_calls", "selector_input", "selector_cached", "selector_output", "turn_s"]
                       if automatic else []))
    for turn, prompt in enumerate(CODING if coding else PROMPTS, 1):
        if turn > 1:
            time.sleep(args.pause)
        resume = ["--resume"] if turn > 1 else []
        start = time.monotonic()
        result = subprocess.run(command + resume + ["--", prompt], cwd=project, env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                check=True, timeout=300)
        elapsed = time.monotonic() - start
        rows = json.loads((home / "stats.json").read_text())
        stats = max((row for row in rows if row["modelID"] == args.model),
                    key=lambda row: row["lastUsedAt"])
        last = stats["lastRequest"]
        counts = {key: sum(row.get(key, 0) for row in rows)
                  for key in ("callCount", "inputTokens", "cachedTokens", "outputTokens")}
        calls = counts["callCount"] - previous.get("callCount", 0)
        if calls not in expected_calls or last["modelID"] != args.model:
            raise RuntimeError(f"Unexpected request count or model on turn {turn}: "
                               f"{calls} calls to {last['modelID']}")
        # A local or reused choice has no selector call. A helper can have
        # its own ledger row. Keep the original columns specific to the answer.
        selector = []
        if automatic:
            selector.append(calls - 1)
            for key in ("inputTokens", "cachedTokens", "outputTokens"):
                selector.append(counts[key] - previous.get(key, 0) - (last.get(key) or 0))
            selector.append(elapsed)
        previous = counts
        wall = last["requestWallSeconds"]
        writer.writerow([turn, last["inputTokens"], last.get("cachedTokens"),
                         last["outputTokens"], last.get("reasoningTokens"),
                         last.get("firstTokenSeconds"), wall,
                         last["outputTokens"] / wall if wall > 0 else None,
                         stats.get("lastOutputTokensPerSecond"),
                         last.get("serverDecodeTokensPerSecond"), last["tokensEstimated"]]
                        + ([len(result.stdout.strip()), hashlib.sha256(result.stdout).hexdigest()]
                           if coding else []) + selector)
        sys.stdout.flush()
        if not result.stdout.strip():
            raise RuntimeError(f"No reply on turn {turn}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--model", default="gpt-oss:20b")
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--effort-model", help="local (no calls) or PROVIDER::MODEL")
    parser.add_argument("--thinking-budget", type=int)
    parser.add_argument("--suite", choices=("short", "coding"), default="short",
                        help="Three short prompts or a twelve-turn C and Chapel chat")
    parser.add_argument("--pause", type=float, default=4, help="Seconds between turns")
    options = parser.parse_args()
    if not 0 < options.port < 65536 or not 0 <= options.pause < float("inf"):
        parser.error("Expected a local port and a nonnegative pause")
    with tempfile.TemporaryDirectory(prefix="cfllm-pmai-") as directory:
        run(options, Path(directory))
