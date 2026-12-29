"""Exercise the acceptance gate and persistent state without a GPU or checkpoint."""
import contextlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("evolve", "tools/gemma-evolve.py")
evolve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evolve)
cases = [dict(id="sum", prompt="two plus two", text="4")]
choice = {"finish_reason": "stop", "message": {"content": "4"}}
assert evolve.grade(cases[0], choice)
assert not evolve.grade(cases[0], dict(choice, finish_reason="length"))
assert not evolve.grade(dict(json=[1]), {"finish_reason": "stop", "message": {"content": "[1]!"}})
fn = {"name": "lookup", "arguments": '{"key":"abc"}'}
tool = {"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": fn}]}}
assert evolve.grade(dict(tool=dict(name="lookup", arguments=dict(key="abc"))), tool)
assert not evolve.grade(dict(tool=dict(name="lookup", arguments=dict(key="xyz"))), tool)


def fake_build(command, **kwargs):
    output = command[4]
    output.write_bytes(b"fixture")


def capture(path, rows):
    header = struct.pack("<8sQQII32s", b"CF4STAT1", 1024, rows, 21504, 60, bytes(32))
    with path.open("wb") as f:
        f.write(header)
        f.truncate(7258176)


with tempfile.TemporaryDirectory() as d:
    folder = Path(d)
    args = SimpleNamespace(candidate=None, profile=folder/"sample", directory=folder, width=16128,
                           every=100, selection="channels", parent="gemma4:31b", repeat=1,
                           assistant=False, min_speedup=1.05)
    state = folder / "test.json"
    capture(args.profile, 100)
    control = dict(ok=True, seconds=2)
    fast = dict(ok=True, seconds=1)
    runs = [control, fast, control, dict(fast, ok=False), control, dict(fast, seconds=2.1)]
    with patch.object(evolve.subprocess, "run", fake_build), \
         patch.object(evolve.shutil, "disk_usage", return_value=SimpleNamespace(free=2**32)), \
         patch.object(evolve, "server", lambda *_: contextlib.nullcontext(1)), \
         patch.object(evolve, "measure", lambda _, c: runs.pop(0) if "id" in c else control):
        assert evolve.iteration(args, cases, "test")
        selected = json.loads(state.read_text())["selected"]
        assert Path(selected).is_file()
        capture(args.profile, 199)
        assert evolve.iteration(args, cases, "test") is None
        for rows in (200, 300):
            capture(args.profile, rows)
            assert evolve.iteration(args, cases, "test") is False
            latest = json.loads(state.read_text())
            assert latest["rows"] == rows and latest["selected"] == selected
print("Activity thresholds, quality, latency and previous selection passed")
