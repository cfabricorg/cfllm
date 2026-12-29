"""Optional end-to-end CLI and TOML replay checks with Gemma 4 CUDA."""
import json
import os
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
    for name in ("CFLLM_G4_PROFILE", "CFLLM_G4_ADAPT", "CFLLM_CUDA_STAGED"):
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
    assert "source=learned" in trace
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
print("Gemma replay precedence, in-memory drafts, restart and failed save passed")
