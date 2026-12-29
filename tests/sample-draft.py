"""Opt-in seeded HTTP parity check for a local model that supports sampled lookup."""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile

from support import free_port, process, request, root

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("profile", type=Path)
parser.add_argument("--binary", type=Path, default=root / "cfllm")
args = parser.parse_args()


def run(disabled):
    port = free_port()
    env = dict(os.environ, CFLLM_DRAFT_TRACE="1", CFLLM_NO_DRAFT=str(int(disabled)))
    with tempfile.TemporaryFile() as log:
        command = [args.binary.resolve(), "-p", str(port), "-j", "1", args.profile.resolve()]
        with process(command, port, env=env, stderr=log):
            model = json.loads(request(port, "/v1/models"))["data"][0]["id"]
            prompt = "List the integers from 1 to 50, separated by commas. No other words."
            answers = []
            for limit, seed in [(40, 6), (23, 19)]:
                body = dict(model=model, messages=[dict(role="user", content=prompt)],
                            enable_thinking=False, temperature=1.15, top_p=.97,
                            top_k=64, seed=seed, max_tokens=limit)
                reply = json.loads(request(port, "/v1/chat/completions", body))
                answers.append((reply["choices"], reply["usage"]["completion_tokens"]))
        log.seek(0)
        trace = re.findall(rb"proposed=(\d+) matched=(\d+)", log.read())
        proposed = sum(int(p) for p, _ in trace)
        assert bool(proposed) != disabled, (disabled, trace)
        print(model, "disabled" if disabled else "automatic", "proposals", proposed,
              "matched", sum(int(m) for _, m in trace), flush=True)
        return answers


baseline = run(True)
automatic = run(False)
assert baseline == automatic, (baseline, automatic)
print("Seeded completions and token counts match")
