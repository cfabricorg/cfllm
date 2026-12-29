"""Optional real-weight check of Qwen3 learning and tool argument correction."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("--cuda", action="store_true")
parser.add_argument("--adapter", type=Path)
args = parser.parse_args()
device = "cuda" if args.cuda else "cpu"
env = dict(os.environ, CFLLM_DRAFT_TRACE="1")
env.pop("CFLLM_NO_DRAFT", None)

template = (root/"tests/data/gemma4-weather.json").read_text()
cities = ["Paris", "Paris", "Osaka", "Cairo", "Cairo"]
queries = "".join(json.dumps(json.loads(template.replace("Paris", city)))+"\n" for city in cities)


def run(profile, *flags):
    adapter = ["--adapter", args.adapter.resolve()] if args.adapter else []
    result = subprocess.run([root/"cfllm", *flags, *adapter, "-n", "72", "run", profile,
                             "--chat-stream", "-"], cwd=root, env=env, input=queries,
                            text=True, capture_output=True, timeout=1200)
    assert result.returncode == 0, (result.stderr, result.stdout)
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(replies) == len(cities)
    for city, reply in zip(cities, replies):
        call, = reply["tool_calls"]
        assert call["function"] == {"name": "weather", "arguments": {"city": city}}, reply
    trace = re.findall(r"proposed=(\d+) matched=(\d+) source=learned", result.stderr)
    return result.stdout, [(int(p), int(m)) for p, m in trace]


with tempfile.TemporaryDirectory() as tmp:
    profile = Path(tmp)/"worker.toml"
    profile.write_text(f'[qwen3]\nweights = {json.dumps(str(args.model.resolve()))}\n'
                       f'device = "{device}"\nlearn = true\n')
    baseline, disabled = run(profile, "--no-learn")
    learned, matches = run(profile)
    assert not disabled and baseline == learned
    assert any(p == m and m > 1 for p, m in matches), matches
    assert any(m < p for p, m in matches), matches
    assert list(Path(tmp).iterdir()) == [profile]
    print(f"Qwen3 {device} verified {sum(m for _, m in matches)} learned tokens, "
          "corrected arguments and matched all five tool calls")
