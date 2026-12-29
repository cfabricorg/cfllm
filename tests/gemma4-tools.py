"""Optional end-to-end CUDA test. The client supplies a fixed local tool result."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
env = dict(os.environ, PATH="")
body = json.loads((root / "tests/data/gemma4-weather.json").read_text())
named = {"type": "function", "function": {"name": "weather"}}


def followup(message, http=False):
    assert message["role"] == "assistant", message
    call, = message["tool_calls"]
    fn = call["function"]
    args = json.loads(fn["arguments"]) if http else fn["arguments"]
    assert call["id"] and call["type"] == "function" and fn["name"] == "weather", call
    assert args == {"city": "Paris"}, args
    result = {"role": "tool", "tool_call_id": call["id"], "content": "17 degrees Celsius."}
    return dict(body, messages=[*body["messages"], message, result])


def cli():
    model = sys.argv[2] if len(sys.argv) > 2 else "gemma4:31b"
    cmd = ["./cfllm", "--cuda", "-q", "-n", "64", "run", model]
    with subprocess.Popen([*cmd, "--chat-stream", "-"], cwd=root, env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def request(data):
            print(json.dumps(data), file=proc.stdin, flush=True)
            return json.loads(proc.stdout.readline())

        result = request(followup(request(body)))
        assert "17" in result["content"] and "tool_calls" not in result and "thought" not in result["content"], result
        proc.stdin.close()
        assert proc.wait() == 0
    short = subprocess.run([*cmd[:3], "-n", "1", "run", model, "--chat", "-"],
                           cwd=root, env=env, input=json.dumps(dict(body, tool_choice=named), indent=2),
                           capture_output=True, text=True)
    assert short.returncode and not short.stdout and "Incomplete" in short.stderr, short
    print("Gemma 4 CUDA CLI call, result and truncation checks passed")


def server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(["./cfllm", "--cuda", "-p", str(port), "etc/gemma4.toml"], cwd=root, env=env)
    try:
        for _ in range(3000):
            if proc.poll() is not None:
                raise RuntimeError("Gemma server exited")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except ConnectionRefusedError:
                time.sleep(.1)
        else:
            raise TimeoutError("Gemma server did not start")

        def request(data, status=200):
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
            try:
                payload = dict(model="gemma4:31b", temperature=0)
                payload.update(data)
                client.request("POST", "/v1/chat/completions", json.dumps(payload),
                               {"Content-Type": "application/json"})
                response = client.getresponse()
                raw = response.read().decode()
                assert response.status == status, (response.status, raw)
                if data.get("stream"):
                    assert raw.endswith("data: [DONE]\n\n"), raw
                    return [json.loads(s[6:])["choices"][0] for s in raw.splitlines() if s.startswith("data: {")]
                return json.loads(raw)
            finally:
                client.close()

        request(dict(body, tool_choice={"type": "function", "function": {"name": "other"}}), 400)
        short = request(dict(body, tool_choice=named, max_tokens=1))["choices"][0]
        assert short["finish_reason"] == "length" and "tool_calls" not in short["message"], short
        choice = request(body)["choices"][0]
        assert choice["finish_reason"] == "tool_calls", choice
        next_turn = followup(choice["message"], True)
        result = request(next_turn)["choices"][0]
        assert "17" in result["message"]["content"] and result["finish_reason"] == "stop", result
        # PMAI may remove tools on the final turn and split a result into text parts.
        messages = next_turn["messages"]
        parts = [{"type": "text", "text": "Paris weather"}, {"type": "text", "text": "17 degrees Celsius."}]
        retired = [*messages[:-1], dict(messages[-1], content=parts)]
        result = request(dict(model="gemma4", messages=retired))["choices"][0]
        assert "17" in result["message"]["content"] and result["finish_reason"] == "stop", result
        assert "tool_calls" not in result["message"], result
        events = request(dict(body, tool_choice=named, stream=True, temperature=0.1, top_k=16, seed=42))
        assert events[-1]["finish_reason"] == "tool_calls", events
        call, = [c for e in events for c in e["delta"].get("tool_calls", [])]
        assert call["index"] == 0
        followup({"role": "assistant", "tool_calls": [call]}, True)
        print("Gemma 4 CUDA HTTP tool choice, argument JSON, results, streaming and rejection passed")
    finally:
        proc.terminate()
        proc.wait(timeout=120)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] not in ("cli", "server"):
        raise SystemExit("usage: gemma4-tools.py [cli [GGUF] | server]")
    if len(sys.argv) == 1 or sys.argv[1] == "cli":
        cli()
    if len(sys.argv) == 1 or sys.argv[1] == "server":
        server()
