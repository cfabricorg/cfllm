#!/usr/bin/env python3
"""Time a fresh three-turn conversation using pmai's own request stats."""
import argparse
import csv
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
        "pmai", "--no-tools", "--provider", "openai",
        "--base-url", f"http://127.0.0.1:{args.port}/v1", "--model", args.model,
        "--effort", args.effort, "--system", "Give concise and accurate answers.",
    ]
    writer = csv.writer(sys.stdout)
    writer.writerow(["turn", "input", "cached", "output", "reasoning", "first_s",
                     "wall_s", "wall_tok_s", "pmai_tok_s", "decode_tok_s", "estimated"])
    for turn, prompt in enumerate(PROMPTS, 1):
        if turn > 1:
            time.sleep(args.pause)
        resume = ["--resume"] if turn > 1 else []
        result = subprocess.run(command + resume + ["--", prompt], cwd=project, env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                check=True, timeout=300)
        if not result.stdout.strip():
            raise RuntimeError(f"No reply on turn {turn}")
        stats, = json.loads((home / "stats.json").read_text())
        last = stats["lastRequest"]
        if stats["callCount"] != turn or last["modelID"] != args.model:
            raise RuntimeError("Expected one request per turn on the selected model")
        wall = last["requestWallSeconds"]
        writer.writerow([turn, last["inputTokens"], last.get("cachedTokens"),
                         last["outputTokens"], last.get("reasoningTokens"),
                         last.get("firstTokenSeconds"), wall,
                         last["outputTokens"] / wall if wall > 0 else None,
                         stats.get("lastOutputTokensPerSecond"),
                         last.get("serverDecodeTokensPerSecond"), last["tokensEstimated"]])
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--model", default="gpt-oss:20b")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--pause", type=float, default=4, help="Seconds between turns")
    options = parser.parse_args()
    if not 0 < options.port < 65536 or not 0 <= options.pause < float("inf"):
        parser.error("Expected a local port and a nonnegative pause")
    with tempfile.TemporaryDirectory(prefix="cfllm-pmai-") as directory:
        run(options, Path(directory))
