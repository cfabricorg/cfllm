"""Optional end-to-end CLI and TOML replay checks with Gemma 4 CUDA."""
import json
import os
import re
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
prompt = {"messages": [{"role": "user", "content": "Answer with exactly these five words: blue green white amber red"}],
          "temperature": 0}


def run(learn, *options, times=1):
    profile.write_text('[gemma4]\nweights = "gemma4:31b"\ndevice = "cuda"\ncontext = 1024\n' + learn)
    env = dict(os.environ, CFLLM_G4_TRACE="1", CFLLM_G4_LEARN=str(work/"env"))
    for name in ("CFLLM_G4_PROFILE", "CFLLM_G4_ADAPT", "CFLLM_CUDA_STAGED", "CFLLM_NO_DRAFT"):
        env.pop(name, None)
    result = subprocess.run([root/"cfllm", "-n", "32", *options, "run", profile, "--chat-stream", "-"],
                            input=(json.dumps(prompt)+"\n")*times, text=True, capture_output=True,
                            timeout=600, cwd=root, env=env)
    assert result.returncode == 0, result.stderr
    replies = [json.loads(row) for row in result.stdout.splitlines()]
    assert len(replies) == times and all(reply == replies[0] for reply in replies), replies
    return replies[0], result.stderr


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    profile = work/"teacher.toml"
    replay = work/"teacher.replay"
    setting = 'learn = "teacher.replay"'
    expected, trace = run(setting, "--learn", times=2)
    assert "Gemma prefill source=learned proposed=5 matched=5" in trace, trace
    assert not replay.exists() and not (work/"env").exists()
    assert run(setting, "--no-learn")[0] == expected
    assert not replay.exists() and not (work/"env").exists()
    assert run(setting)[0] == expected
    assert replay.stat().st_mode & 0o777 == 0o600
    assert struct.unpack_from("<i", replay.read_bytes(), 40)[0] == 1
    reply, trace = run("learn = false", "--learn=" + str(replay))
    assert reply == expected and "source=learned" in trace
    assert struct.unpack_from("<i", replay.read_bytes(), 40)[0] == 2
    assert run("learn = false")[0] == expected
    assert not (work/"env").exists()
    assert run("")[0] == expected and (work/"env").is_file()

    # Simulate failure after a successful open. The old replay must stay
    # intact and a CLI collecting a dataset must report the failed write.
    previous = replay.read_bytes()
    with subprocess.Popen([root/"cfllm", "-n", "32", "--learn=" + str(replay), "run",
                           profile, "--chat-stream", "-"], cwd=root, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        Path(f"{replay}.{proc.pid}.tmp").touch()
        try:
            _, error = proc.communicate(json.dumps(prompt)+"\n", timeout=600)
        finally:
            if proc.poll() is None:
                proc.kill()
        assert proc.returncode and "Cannot save Gemma learning data" in error, error
    assert replay.read_bytes() == previous
    # Exercise a full match, a different argument and a rewind after it.
    weather = (root/"tests/data/gemma4-weather.json").read_text()
    cities = ("Paris", "Paris", "Osaka", "Cairo", "Osaka", "Paris")
    prompts = "".join(json.dumps(json.loads(weather.replace("Paris", city)))+"\n" for city in cities)
    env = dict(os.environ, CFLLM_G4_TRACE="1")
    for name in ("CFLLM_G4_PROFILE", "CFLLM_G4_ADAPT", "CFLLM_CUDA_STAGED", "CFLLM_NO_DRAFT"):
        env.pop(name, None)
    env.pop("CFLLM_G4_LEARN", None)
    def chat(*flags):
        p = subprocess.run([root/"cfllm", "-n", "48", *flags, "run", profile, "--chat-stream", "-"],
                           input=prompts, text=True, capture_output=True, timeout=600, cwd=root, env=env)
        assert p.returncode == 0, p.stderr
        return p.stdout, p.stderr
    baseline, _ = chat("--no-learn")
    replies, trace = chat("--learn")
    assert baseline == replies
    rows = replies.splitlines()
    assert len(rows) == len(cities)
    for row, city in zip(rows, cities):
        call, = json.loads(row)["tool_calls"]
        assert call["function"] == {"name": "weather", "arguments": {"city": city}}, call
    checks = re.findall(r"Gemma prefill source=learned proposed=(\d+) matched=(\d+)", trace)
    assert "value copied from the prompt" in trace, trace
    assert any(p == m for p, m in checks) and any(int(m) < int(p) for p, m in checks), trace
    # A new city changes the last 24 prompt tokens. With the 27-token
    # draft the teacher must score more than one 32-row tile at once.
    template = (root/"tests/data/gemma4-forecast.json").read_text()
    cities = ("Paris", "Osaka", "Cairo", "New York", "Cape Town")
    requests = [template.replace("Paris", city) for city in cities]
    requests[-1] = requests[-1].replace("3 days in Celsius", "4 days in Fahrenheit")
    prompts = "".join(json.dumps(json.loads(q))+"\n" for q in requests)
    baseline, _ = chat("--no-learn")
    replies, trace = chat("--learn")
    assert replies == baseline
    assert "Gemma prefill source=learned proposed=27 matched=27" in trace, trace
    # The last prompt changes all three fields, including capitalization.
    final = trace.split("Gemma decode begin")[-1]
    assert "several values copied from the prompt" in final, final
    assert "Gemma prefill source=learned proposed=28 matched=28" in final, final
    assert len(replies.splitlines()) == len(cities)
    for row, city in zip(replies.splitlines(), cities):
        call, = json.loads(row)["tool_calls"]
        changed = city == "Cape Town"
        args = dict(city=city, unit="fahrenheit" if changed else "celsius", days=4 if changed else 3)
        assert call["function"] == dict(name="get_weather_forecast", arguments=args), call
    # Import the first two turns as reviewed JSONL. The first live
    # request changes all three arguments. Keep the labels off disk replay.
    original = profile.read_text()
    examples = work/"teacher.jsonl"
    labels = []
    for req, row in zip(requests[:2], replies.splitlines()):
        example = json.loads(req)
        example["messages"].append(json.loads(row))
        labels.append(json.dumps(example)+"\n")
    examples.write_text("".join(labels))
    prompts = json.dumps(json.loads(requests[-1]))+"\n"
    profile.write_text(original+'\nlearn_from = "teacher.jsonl"\n')
    seeded, trace = chat()
    assert seeded.strip() == replies.splitlines()[-1], seeded
    assert "Gemma prefill source=learned proposed=28 matched=28" in trace, trace
    fresh = work/"fresh.replay"
    profile.write_text(original+'\nlearn_from = "absent.jsonl"\n')
    again, trace = chat("--learn-from", examples, "--learn=" + str(fresh))
    assert again == seeded and "several values copied" in trace, trace
    assert struct.unpack_from("<i", fresh.read_bytes(), 40)[0] == 1
    assert examples.read_text() == "".join(labels)
    assert chat("--no-learn")[0] == seeded
    profile.write_text(original)
    # This prompt ends in a single FP32 row after one complete tile.
    # An intervening request invalidates the first prediction, even when
    # a previous occurrence is still available in the replay history.
    long = {"messages": [{"role": "user", "content":
            "Write the numbers from one through twenty in English in lowercase, "
            "separated by spaces. No extra words."}]}
    prompts = "".join(json.dumps(q)+"\n" for q in (long, long, prompt, long))
    baseline, _ = chat("--no-learn")
    replies, trace = chat("--learn")
    assert replies == baseline
    assert trace.count("Gemma reused FP32 prompt prediction") == 1, trace
    assert "Gemma decode source=learned proposed=19 matched=19" in trace, trace
print("Gemma replay precedence, restart, failed save and verified tool corrections passed")
