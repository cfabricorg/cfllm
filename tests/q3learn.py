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
parser.add_argument("--tensor-cores", action="store_true")
parser.add_argument("--adapter", type=Path)
args = parser.parse_args()
if args.tensor_cores and not args.cuda:
    parser.error("--tensor-cores requires --cuda")
device = "cuda" if args.cuda else "cpu"
env = dict(os.environ, CFLLM_DRAFT_TRACE="1")
env.pop("CFLLM_NO_DRAFT", None)

template = (root/"tests/data/gemma4-weather.json").read_text()
cities = ["Paris", "Paris", "Osaka", "Cairo", "Cairo"]


def run(profile, *flags, cities=cities, forecast=None):
    source = forecast or template
    queries = "".join(json.dumps(json.loads(source.replace("Paris", city)))+"\n" for city in cities)
    adapter = ["--adapter", args.adapter.resolve()] if args.adapter else []
    result = subprocess.run([root/"cfllm", *flags, *adapter, "-n", "72", "run", profile,
                             "--chat-stream", "-"], cwd=root, env=env, input=queries,
                            text=True, capture_output=True, timeout=1200)
    assert result.returncode == 0, (result.stderr, result.stdout)
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(replies) == len(cities)
    for city, reply in zip(cities, replies):
        call, = reply["tool_calls"]
        expected = {"name": "weather", "arguments": {"city": city}}
        if forecast:
            expected = {"name": "get_weather_forecast",
                        "arguments": {"city": city, "days": 4, "unit": "fahrenheit"}}
        assert call["function"] == expected, reply
    if len(cities)==5 and "--no-learn" not in flags:
        assert "value copied from the prompt" in result.stderr, result.stderr
    trace = re.findall(r"proposed=(\d+) matched=(\d+) source=learned", result.stderr)
    return result.stdout, [(int(p), int(m)) for p, m in trace]


with tempfile.TemporaryDirectory() as tmp:
    profile = Path(tmp)/"worker.toml"
    profile.write_text(f'[qwen3]\nweights = {json.dumps(str(args.model.resolve()))}\n'
                       f'device = "{device}"\nlearn = true\n')
    online = profile.read_text()
    if args.tensor_cores:
        online += "tensor_cores = true\n"
    profile.write_text(online + 'learn_from = "absent.jsonl"\n')
    # Compare opt-in Tensor Core verification to the original FP32 path too.
    baseline, disabled = run(profile, "--no-learn", "--no-tensor-cores")
    profile.write_text(online)
    learned, matches = run(profile)
    assert not disabled and baseline == learned
    assert any(p == m and m > 1 for p, m in matches), matches
    assert any(m < p for p, m in matches), matches
    assert list(Path(tmp).iterdir()) == [profile]
    print(f"Qwen3 {device} verified {sum(m for _, m in matches)} learned tokens, "
          "corrected arguments and matched all five tool calls")

    # A teacher used a different city. Even the first live tool call
    # should benefit, and no part of the wrong argument may escape.
    example = json.loads(template.replace("Paris", "Lisbon"))
    example["stop_at_eos"] = True
    example["messages"].append({
        "role": "assistant", "content": "",
        "tool_calls": [{"type": "function", "id": "call_1", "function": {
            "name": "weather", "arguments": {"city": "Lisbon"}}}],
    })
    seed = profile.with_name("reviewed.jsonl")
    data = json.dumps(example) + "\n"
    seed.write_text(data)
    profile.write_text(online.replace("learn = true", 'learn_from = "reviewed.jsonl"'))
    seeded, first = run(profile, cities=cities[:1])
    assert seeded == baseline.splitlines()[0] + "\n"
    assert any(m > 1 for p, m in first), first
    assert any(m < p for p, m in first), first
    assert seed.read_text() == data
    print(f"Qwen3 {device} verified {sum(m for _, m in first)} tokens from a teacher "
          "and corrected the city on the first request")

    # With two distinct values the student can propose a complete
    # unseen argument. "Osaka" also changes length when re-tokenized.
    data += json.dumps(example).replace("Lisbon", "Berlin") + "\n"
    seed.write_text(data)
    copied, matches = run(profile, cities=cities[2:4])
    assert copied.splitlines() == baseline.splitlines()[2:4]
    assert len(matches) == 2 and all(p == m and p >= 16 for p, m in matches), matches
    assert seed.read_text() == data
    print(f"Qwen3 {device} verified both tool calls with unseen arguments")

    # Gemma labels use alphabetical key order. Qwen3 can follow the
    # declaration instead. All three live arguments change together.
    forecast = (root/"tests/data/gemma4-forecast.json").read_text()
    example = json.loads(forecast)
    example["stop_at_eos"] = True
    example["messages"].append({
        "role": "assistant", "content": "",
        "tool_calls": [{"type": "function", "id": "call_1", "function": {
            "name": "get_weather_forecast", "arguments": {"city": "Paris", "days": 3, "unit": "celsius"}}}],
    })
    data = "".join(json.dumps(example).replace("Paris", city) + "\n" for city in ("Paris", "Osaka"))
    seed.write_text(data)
    other = forecast.replace("3 days in Celsius", "4 days in Fahrenheit")
    _, matches = run(profile, cities=["Cape Town"], forecast=other)
    assert sum(m for _, m in matches) >= 34 and all(p == m for p, m in matches), matches
    assert seed.read_text() == data
    print(f"Qwen3 {device} verified three new arguments from reordered teacher labels")
