"""Opt-in real checkpoint checks. Uses the pinned Q4 and BF16 snapshots."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def run(op, model, device, *args, fail=False, env=None):
    p = subprocess.run(["./cfllm", "diffusion", op, model, device, *args],
                       capture_output=True, timeout=300, env=env)
    assert (p.returncode > 0 if fail else p.returncode == 0), (model, args, p.stderr)
    return p


def check(model, chat):
    losses = []
    answers = []
    for device in ("--cpu", "--cuda-compact", "--cuda"):
        p = run("eval", model, device, chat)
        score = re.search(rb"masked=2 correct=\d+ loss=([0-9.]+)", p.stderr)
        assert score, p.stderr
        losses.append(float(score[1]))
        if device != "--cpu":
            p = run("run", model, device, "What is 2 + 2?", "-n", "16", "--steps", "8")
            assert b"4" in p.stdout and b"device_bytes=" in p.stderr, p
            answers.append(p.stdout)
    assert max(losses)-min(losses) < .003, (model, losses)
    assert answers[0] == answers[1], answers
    print(model, "CPU, compact, packed loss", losses, answers[0].strip())


parser = argparse.ArgumentParser()
parser.add_argument("--causal", help="optional unmodified Qwen3-0.6B directory")
options = parser.parse_args()
def converse(cold):
    env = os.environ.copy()
    env.pop("CFLLM_NO_DIFF_CACHE", None)
    if cold:
        env["CFLLM_NO_DIFF_CACHE"] = "1"
    p = subprocess.run(["./cfllm", "chat", "qwen3-bd3lm:0.6b", "--block-size", "8", "-n", "16"],
                       input="What is 2 + 2?\nRepeat that answer.\n/clear\nWhat is 2 + 2?\n/bye\n",
                       capture_output=True, text=True, timeout=300, check=True, env=env)
    assert p.stderr.count("BD3LM ") == 1 and p.stdout.count("4") >= 2, p
    counts = re.findall(r"(\d+) new prompt tokens, (\d+) cached", p.stderr)
    assert len(counts) == 3, p.stderr
    return p.stdout, [(int(a), int(b)) for a, b in counts]


answer, warm = converse(False)
control, cold = converse(True)
assert answer == control and [(a+b, 0) for a, b in warm] == cold
assert warm[0] == warm[2] and warm[0][1] == 0
assert warm[1][1] >= warm[0][0]//8*8 > 0 and warm[1][1] % 8 == 0
if options.causal:
    answers = []
    for block in ("7", "32"):
        result = run("run", options.causal, "--cuda", "--mode", "ar", "-n", "16",
                     "--block-size", block, "What is 2 + 2?")
        answers.append(result.stdout)
    assert b"4" in answers[0] and answers[0] == answers[1]
    run("run", options.causal, "--cuda", "--mode", "block", "test", fail=True)

with tempfile.TemporaryDirectory() as root:
    chat = Path(root) / "chat.jsonl"
    chat.write_text(json.dumps({"messages": [{"role": "user", "content": "A cat "},
                                             {"role": "assistant", "content": "sat"}]}) + "\n")
    for model in ("qwen3-diffusion:0.6b", "qwen3-bd3lm:0.6b", "qwen3-mdlm:0.6b"):
        check(model, chat)
    q4 = "qwen3-diffusion:0.6b"
    run("infill", q4, "--cuda", "before<mask>after", fail=True)
    p = run("infill", "qwen3-mdlm:0.6b", "--cuda", "Once<mask>time", "-n", "5")
    assert b"generated=5 " in p.stderr and b"<mask>" not in p.stdout
    adapter = Path(root) / "demo.adapter"
    run("tune", q4, "--cuda", chat, adapter, "--epochs", "2")
    run("eval", q4, "--cuda", chat, "--adapter", adapter)
    # Force an initial partial block, a whole one, a tail and a repeated
    # pass through the same KV allocation. Compare prompt and output counts.
    direct = dict(os.environ, CFLLM_NO_DIFF_GRAPH="1")
    for device, env in (("--cuda-compact", None), ("--cuda", direct), ("--cuda", None)):
        p = run("run", q4, device, "Write a C function that returns the larger of two integers. Code only.",
                "-n", "64", "--steps", "16", "--repeat", "3", env=env)
        assert p.stderr.count(b"prompt=27 generated=64 passes=21 ") == 3, p.stderr
        if env is direct:
            expected = p.stdout
        elif device == "--cuda":
            assert p.stdout == expected
print("Qwen3 diffusion CUDA checks passed")
