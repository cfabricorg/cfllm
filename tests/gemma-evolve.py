"""Exercise the acceptance gate and persistent state without a GPU or checkpoint."""
import contextlib
import importlib.util
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
from support import root
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("evolve", root/"tools/gemma-evolve.py")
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
        f.write(struct.pack("<Q", rows))
        for layer in range(60):
            f.seek(64+262144*8+layer*21504*4)
            f.write(struct.pack("<f", 1.0))
        f.truncate(7258176)


with tempfile.TemporaryDirectory() as d:
    folder = Path(d)
    args = SimpleNamespace(candidate=None, profile=folder/"sample", directory=folder, width=16128,
                           every=100, selection="channels", parent="gemma4:31b", repeat=1,
                           assistant=False, min_speedup=1.05, distill=None)
    state = folder / "test.json"
    capture(args.profile, 100)
    stats = json.loads(subprocess.check_output([evolve.BINARY, "inspect", args.profile, "--keep", ".5"]))
    assert stats["keep"] == 10752 and stats["unique_ids"] == 1 and stats["top1024"] == 1
    assert stats["channels"]["mean"] == stats["blocks"]["worst"] == 1
    control = dict(ok=True, seconds=2)
    fast = dict(ok=True, seconds=1)
    runs = [control, fast, control, dict(fast, ok=False), control, dict(fast, seconds=2.1)]
    with patch.object(evolve.subprocess, "check_call", fake_build), \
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

def make_replay(tokens):
    data = bytearray(131632)
    struct.pack_into("<8s32sii", data, 0, b"CF4DATA1", bytes(32), len(tokens), len(tokens))
    for i, t in enumerate(tokens):
        struct.pack_into("<iiii", data, 48+i*2056, 1, 2, t, 42)
    return data


with tempfile.TemporaryDirectory() as d:
    folder = Path(d)
    args.profile = folder / "calibration"
    args.directory = folder
    args.distill = folder / "replay"
    capture(args.profile, 100)
    args.distill.write_bytes(make_replay([7, 7]))
    assert evolve.iteration(args, cases, "fit") is None
    original = make_replay([7, 8])
    args.distill.write_bytes(original)

    def verify_frozen(command, **kwargs):
        assert command[-2] == "--distill"
        args.distill.write_bytes(make_replay([7, 9]))
        assert command[-1].read_bytes() == original
        fake_build(command)

    with patch.object(evolve.subprocess, "check_call", verify_frozen), \
         patch.object(evolve.shutil, "disk_usage", return_value=SimpleNamespace(free=2**32)), \
         patch.object(evolve, "compare", return_value=dict(passed=True, accepted=True, median_speedup=2)):
        assert evolve.iteration(args, cases, "fit")
        report = json.loads((folder/"fit.json").read_text())
        assert report["replay_sha256"] == hashlib.sha256(original).hexdigest()
        assert report["examples"] == report["unique_prompts"] == 2
        capture(args.profile, 200)
        args.distill.write_bytes(original)
        assert evolve.iteration(args, cases, "fit") is None
    for sample in (bytes([1])*32, bytes(32)):
        invalid = make_replay([7, 262144 if sample == bytes(32) else 8])
        invalid[8:40] = sample
        args.distill.write_bytes(invalid)
        try:
            subprocess.check_output([evolve.BINARY, "inspect", args.profile, "--replay", args.distill],
                                    stderr=subprocess.PIPE)
        except subprocess.CalledProcessError:
            pass
        else:
            raise AssertionError("incorrect parent or invalid token accepted")
print("Gemma replay snapshots, split eligibility and freshness passed")

# A malformed incoming snapshot cannot stop the serving parent.
args.serve_port = None
with patch.object(evolve, "iteration", side_effect=ValueError("profile width")), \
     patch.object(evolve.time, "sleep", side_effect=SystemExit) as pause, \
     patch.object(Path, "exists", return_value=True):
    try:
        evolve.watch(args, cases, "fit")
    except SystemExit:
        pass
    pause.assert_called_once_with(30)
