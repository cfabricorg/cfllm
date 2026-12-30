"""Check seeded HTTP parity with sampled lookup or CUDA DFlash2."""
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
parser.add_argument("--dflash", action="store_true", help="require sampled CUDA DFlash2")
args = parser.parse_args()


def run(disabled):
    port = free_port()
    env = dict(os.environ, CFLLM_DRAFT_TRACE="1", CFLLM_NO_DRAFT=str(int(disabled)))
    with tempfile.TemporaryFile() as log:
        command = [args.binary.resolve(), "-p", str(port), "-j", "1"]
        if args.dflash:
            command.extend(["--cuda", "--dflash"])
        command.append(args.profile.resolve())
        with process(command, port, env=env, stderr=log):
            model = json.loads(request(port, "/v1/models"))["data"][0]["id"]
            prompt = "List the integers from 1 to 50, separated by commas. No other words."
            answers = []
            cases = [(40, 6, prompt), (23, 19, prompt)]
            if args.dflash:
                # Exercise a less predictable continuation and a short tail.
                rainy = "Describe a rainy day in a new city."
                # Switch topics before retrying with the same seed. A new
                # seed must still follow its own target draws.
                cases.extend([(53, 17, rainy), (6, 42, "Explain long division."),
                              (53, 17, rainy), (32, 23, rainy)])
            for limit, seed, prompt in cases:
                body = dict(model=model, messages=[dict(role="user", content=prompt)],
                            enable_thinking=False, temperature=1.15, top_p=.97,
                            top_k=64, seed=seed, max_tokens=limit)
                reply = json.loads(request(port, "/v1/chat/completions", body))
                answers.append((reply["choices"], reply["usage"]["completion_tokens"]))
        log.seek(0)
        pattern = (rb"DFlash2 blocks=\d+ proposed=(\d+) accepted=(\d+)" if args.dflash
                   else rb"proposed=(\d+) matched=(\d+)")
        report = log.read()
        trace = re.findall(pattern, report)
        if args.dflash and not disabled:
            assert len(trace) == len(cases) and any(int(m) for _, m in trace), trace
            assert b"DFlash2 used " in report, report
            if b"Qwen4 Tensor Cores:" in report:
                # The packed path refreshes guesses after every pass.
                counts = re.findall(rb"DFlash2 blocks=(\d+).*? tiles=(\d+)", report)
                assert len(counts) == len(trace) and all(b == t for b, t in counts), counts
                if answers[4][1] == 53:
                    assert counts[4] == (b"2", b"2"), counts
                    assert trace[4] == (b"50", b"50"), trace
            assert answers[2] == answers[4] and answers[4][0] != answers[5][0]
        proposed = sum(int(p) for p, _ in trace)
        assert bool(proposed) != disabled, (disabled, trace)
        print(model, "disabled" if disabled else "automatic", "proposals", proposed,
              "matched", sum(int(m) for _, m in trace), flush=True)
        return answers


baseline = run(True)
automatic = run(False)
assert baseline == automatic, (baseline, automatic)
print("Seeded completions and token counts match")
