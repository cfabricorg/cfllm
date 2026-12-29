"""Ask a native decision endpoint first, then reuse cfllm's chat scorer."""
import http.client
import json
import socket
import subprocess

from catalog import read_json, require


def score(binary, endpoint, model, body, timeout):
    with endpoint.request("systemone", timeout, dict(body, model=model.upstream)) as r:
        if r.status == 200:
            return r.status, read_json(r)
        raw = r.read(65536)
        unsupported = (r.status in (405, 501) or (r.status == 404 and b"model" not in raw)
                       or (r.status == 400 and (b"not a llama.cpp decision model" in raw
                                              or b"does not support decisions" in raw)))
        if not unsupported or model.decision_only or body.get("images") or model.profile:
            try:
                error = json.loads(raw)
                if isinstance(error, dict):
                    return r.status, error
            except ValueError:
                pass
            return r.status, {"error": {"message": "provider decision failed"}}

    data = json.dumps(dict(body, model="target")).encode()
    require(len(data) <= 65536, "decision request too large")
    args = [binary, "router", "--score-chat", endpoint.url.rstrip("/"), model.upstream,
            endpoint.key_env, str(timeout), str(len(data))]
    reader, writer = socket.socketpair()
    with reader, writer, subprocess.Popen(args, stdin=writer, stdout=writer) as proc:
        writer.close()
        reader.settimeout(timeout + 1)
        try:
            reader.sendall(data)
            reader.shutdown(socket.SHUT_WR)
            with http.client.HTTPResponse(reader) as reply:
                reply.begin()
                return reply.status, read_json(reply)
        finally:
            if proc.poll() is None:
                proc.terminate()
