"""Loopback transport and process lifetime shared by local tools and tests."""
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import socket
import subprocess
import time

root = Path(__file__).resolve().parents[1]
binary = root / "cfllm"


def free_port(port=0):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        return sock.getsockname()[1]


@contextmanager
def process(command, port, timeout=300, **kwargs):
    proc = subprocess.Popen(command, cwd=root, **kwargs)
    try:
        until = time.monotonic() + timeout
        while proc.poll() is None:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except ConnectionRefusedError:
                if time.monotonic() >= until:
                    raise TimeoutError(f"Server on {port} did not start")
                time.sleep(.05)
        else:
            raise RuntimeError(f"Server exited with {proc.returncode}")
        yield port
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


def server(*args, **kwargs):
    port = free_port()
    return process([binary, "-p", str(port), *args], port, **kwargs)


@contextmanager
def response(port, path, body=None, *, headers=None, timeout=600):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    if body is not None and not isinstance(body, (str, bytes)):
        body = json.dumps(body, separators=(",", ":"))
    try:
        conn.request("GET" if body is None else "POST", path, body,
                     {"Content-Type": "application/json", **(headers or {})})
        yield conn.getresponse()
    finally:
        conn.close()


def request(port, path, body=None, timeout=600):
    with response(port, path, body, timeout=timeout, headers={"Accept": "application/json"}) as reply:
        if reply.status != 200:
            raise RuntimeError(f"{path} returned {reply.status}: {reply.read(200)!r}")
        return json.load(reply)
