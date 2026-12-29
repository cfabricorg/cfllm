"""Optional CUDA checks for verified source predictions. Never execute a reply."""
import argparse
import json
import os
import re
import tempfile

from coding import REWRITES, complete
from support import request, root, server


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("worker", choices=("gemma4", "qwen3", "qwen4"))
args = parser.parse_args()
env = dict(os.environ, CFLLM_DRAFT_TRACE="1", CFLLM_G4_TRACE="1")
for key in ("CFLLM_NO_DRAFT", "CFLLM_G4_LEARN", "CFLLM_G4_ADAPT", "CFLLM_G4_PROFILE"):
    env.pop(key, None)
flags = ["--cuda"]
if args.worker == "gemma4":
    flags.extend(("--no-mtp", "-c", "2048"))
    profile = root/"etc/gemma4.toml"
else:
    flags.append("--tensor-cores")
    profile = root/f"etc/gpu/{args.worker}.toml"

old, new, source = REWRITES[1]
prompt = (f"Change {old} to {new} in this code. Preserve all other text, indentation and comments. "
          "Output just the updated code, no markdown or explanation.\n\n" + source)
answer = source.replace(old, new)


def generate(hint, limit=160):
    message = dict(role="user", content=prompt)
    body = dict(messages=[message])
    if hint is not None:
        body["prediction"] = dict(type="content", content=hint)
    offset = log.tell()
    choice, _, tokens = complete(port, model, body, limit)
    log.seek(offset)
    trace = log.read().decode()
    text = choice["message"]["content"]
    if limit < 160:
        assert choice["finish_reason"] == "length" and tokens == limit, choice
        assert answer.startswith(text), choice
    else:
        assert choice["finish_reason"] == "stop" and text.strip() == answer, choice
    return text, trace


with tempfile.TemporaryFile() as log:
    with server(*flags, "--no-learn", profile, env=env, stderr=log) as port:
        model = json.loads(request(port, "/v1/models"))["data"][0]["id"]
        expected, trace = generate(source)
        assert "predicted text tokens" not in trace
    with server(*flags, "--learn", profile, env=env, stderr=log) as port:
        # The old source is wrong near the beginning. All models must
        # supply the correction, including when a later row is a hit.
        actual, trace = generate(None)
        assert actual == expected and "predicted text tokens" in trace, trace
        actual, trace = generate(source)
        assert actual == expected and "predicted text tokens" in trace, trace
        actual, trace = generate(answer)
        assert actual == expected and "predicted text tokens" in trace, trace
        assert any(int(n) >= 3 for n in re.findall(r"matched=(\d+)", trace)), trace
        actual, trace = generate("wrong " * 16)
        assert actual == expected and "predicted text tokens" in trace, trace
        generate(answer, 5)
        actual, trace = generate("x" * 8300)
        assert actual == expected and "predicted text tokens" not in trace, trace
print(args.worker, "corrected stale source and honored prediction limits and opt-out")
