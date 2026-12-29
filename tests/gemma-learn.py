"""Optional CUDA check for the private learning server, including a real restart."""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from support import chat, free_port, process, root

weather = (root / "tests/data/gemma4-weather.json").read_text()


def request(port, city):
    body = json.loads(weather.replace("Paris", city))
    body.update(model="gemma4:31b", max_tokens=35, temperature=0)
    call, = chat(port, body)["choices"][0]["message"]["tool_calls"]
    fn = call["function"]
    assert fn["name"] == "weather" and json.loads(fn["arguments"]) == {"city": city}, fn


def session(directory, cities, count):
    activity, replay = directory / "activity", directory / "replay"
    port = free_port()
    command = [sys.executable, "tools/gemma-evolve.py", "--watch", "--parent-port", str(port),
               "--profile", activity, "--distill", replay, "--directory", directory,
               "--checks", "tests/data/gemma4-heldout.jsonl", "--every", "8192", "--assistant"]
    log = directory / "server.log"
    with log.open("w") as out:
        env = dict(os.environ, CFLLM_G4_TRACE="1", CFLLM_G4_ADAPT="1")
        with process(command, port, env=env, stdout=out, stderr=out):
            for city in cities:
                request(port, city)
            for _ in range(200):
                if log.read_text().count("Gemma activity:") == len(cities):
                    break
                time.sleep(.1)
            else:
                raise TimeoutError("missing snapshot")
    data = replay.read_bytes()
    assert struct.unpack_from("<i", data, 40)[0] == count
    assert (replay.stat().st_mode & 0o777) == 0o600
    assert activity.read_bytes()[32:64] == data[8:40]
    assert "source=learned" in log.read_text(), log.read_text()


with tempfile.TemporaryDirectory() as tmp:
    session(Path(tmp), ["Paris", "Madrid"], 2)
    session(Path(tmp), ["Paris"], 3)
print("Gemma learned tool calls, target corrections and snapshot restart passed")
