#!/usr/bin/env python3
"""Check CUDA chat continuation across a partial tile, a stop and /clear."""
import json
import subprocess


def chat(draft):
    turns = [
        "Write a Python function to find the first unique element in a list. Include a short example.",
        "Answer with one word. What is the capital of Italy?",
        "Which country is that in?",
        "/clear",
        "Which country is that in?",
        "/bye",
    ]
    command = ["./cfllm", "--json", "--timings", "--cuda", "-n", "48",
               "--dflash" if draft else "--no-dflash", "chat", "etc/qwen4-exuo.toml"]
    output = subprocess.check_output(command, input="\n".join(turns)+"\n", text=True)
    rows = [json.loads(line) for line in output.splitlines()]
    assert len(rows) == 4
    return [r["content"] for r in rows], [r["timings"] for r in rows]


reference, plain = chat(False)
text, speculative = chat(True)
assert text == reference
assert speculative[0]["draft"] == "dflash2"
for timing in (plain, speculative):
    assert timing[0]["generated"] == 48
    assert timing[1]["generated"] < 48
    assert timing[3]["cached_n"] == 0
    for i in (1, 2):
        prev = timing[i-1]
        processed = prev["prompt_n"] + prev["cached_n"] + prev["generated"]
        assert timing[i]["cached_n"] == processed - (i == 1), timing
print("CUDA and DFlash2 chat reuse agree after length and EOS stops")
