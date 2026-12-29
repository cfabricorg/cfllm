"""Exercise the CLI against a local HTTP server. No Hub or large models."""
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading

exe = Path(__file__).resolve().parents[1] / "cfllm"


def string(value):
    return struct.pack("<Q", len(value)) + value


header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
header += string(b"general.architecture") + struct.pack("<I", 8) + string(b"test")
header += string(b"test.weight") + struct.pack("<IQIQ", 1, 1, 0, 0)
model = header + bytes(-len(header) % 32 + 4)
digest = hashlib.sha256(model).hexdigest()


class Download(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        requests.append(self.path)
        data = b"<html>not a model</html>" if self.path == "/bad" else model
        if self.path == "/truncated":
            data = model[:-1]
        if self.path == "/resume" and self.headers.get("Range") == "bytes=32-":
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 32-{len(data)-1}/{len(data)}")
            data = data[32:]
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def cli(*args, ok=True, offline=False):
    env = dict(os.environ, NO_PROXY="127.0.0.1")
    if offline:
        env["PATH"] = ""
    result = subprocess.run([exe, *args], cwd=tmp, capture_output=True, timeout=10,
                            env=env, text=True)
    assert result.returncode == (0 if ok else 1), result
    return (result.stdout if ok else result.stderr).strip()


requests = []
with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Download) as http:
    threading.Thread(target=http.serve_forever, daemon=True).start()
    listing = cli("pull", "--list", offline=True)
    rows = {line.split()[0]: line.split()[1:] for line in listing.splitlines()[1:]}
    assert rows["gemma4:31b-assistant"][1].endswith("/model.safetensors")
    assert rows["glm-4.7-flash"][0] == "18.31"
    assert rows["sophon:4b"][0] == "2.50"
    assert rows["reka-flash:3.1"][0] == "13.61"
    assert rows["reka-flash:3.1"][1].endswith("/RekaAI_reka-flash-3.1-Q4_K_M.gguf")
    assert rows["glm-4.6v-flash:mmproj"][1].endswith("/mmproj-F16.gguf")
    assert not (Path(tmp) / "build").exists()
    url = f"http://127.0.0.1:{http.server_port}"
    link = url + "/download?id=1&file=weights"
    path = cli("pull", link, "--sha256", digest)
    assert (Path(tmp) / path).read_bytes() == model
    with (Path(tmp) / (path + ".lock")).open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert "architecture=test" in cli("inspect", link, offline=True)
        assert cli("pull", link, "--sha256", digest, offline=True) == path
        cli("pull", link, "--sha256", "0"*64, ok=False, offline=True)
    assert "architecture=test" in cli("run", link, "private prompt", ok=False, offline=True)
    assert requests == ["/download?id=1&file=weights"]
    local = Path(tmp) / "local weights"
    local.write_bytes(model)
    assert cli("inspect", local, offline=True) == cli("inspect", path, offline=True)
    assert "architecture=test" in cli("run", local, "hello", ok=False, offline=True)
    cli("pull", link, "--sha256", "0"*64, ok=False)
    cli("pull", url + "/bad", ok=False)
    cli("pull", url + "/truncated", ok=False)
    cli("pull", link + "2", "--sha256", "0"*64, ok=False)
    cli("pull", "file:///etc/hosts", ok=False)
    cache = Path(tmp) / "build/models"
    assistant = cache / "gemma4-31b-assistant.safetensors"
    assistant.write_bytes(model)
    assert "SHA-256 verification failed" in cli("pull", "gemma4:31b-assistant", ok=False, offline=True)
    assistant.unlink()
    assert list(cache.glob("*.gguf")) == [Path(tmp) / path]
    assert not list(cache.glob("*.part"))
    resume = url + "/resume"
    key = hashlib.sha256(resume.encode()).hexdigest()
    part = cache / (key + ".gguf.part")
    part.write_bytes(model[:32])
    result = cli("pull", resume, "--sha256", digest)
    assert not part.exists() and (Path(tmp) / result).read_bytes() == model
    # Seed offline entries to check URL rewriting without contacting providers.
    for raw, args in [
        ("https://raw.githubusercontent.com/o/r/main/dir/m.gguf",
         ["https://github.com/o/r/blob/main/dir/m.gguf"]),
        ("https://huggingface.co/o/r/resolve/v1/dir/m.gguf", ["o/r@v1", "dir/m.gguf"]),
        ("https://huggingface.co/o/r/resolve/main/m.gguf",
         ["https://huggingface.co/o/r/blob/main/m.gguf"]),
    ]:
        key = hashlib.sha256(raw.encode()).hexdigest()
        (cache / (key + ".gguf")).write_bytes(model)
        assert cli("pull", *args, offline=True) == f"build/models/{key}.gguf"
    http.shutdown()
print("GGUF pull, digest checks, source selection and offline cache passed")
