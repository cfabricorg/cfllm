"""One real OpenAI function call and a streamed follow-up per local profile."""
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
profiles = ("stories", "qwen3", "qwen4", "gemma4", "gptoss", "inkling")
weather = dict(type="function", function=dict(
    name="weather", description="Get current weather for a city.",
    parameters=dict(type="object", properties={"city": {"type": "string"}}, required=["city"])))
choice = dict(type="function", function=dict(name="weather"))


def exercise(device, profile):
    print("Testing", profile, device, flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([root/"cfllm", device, "-p", str(port),
                             root/"etc/gpu"/(profile+".toml")], cwd=root)
    try:
        def request(body=None, status=200):
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
            try:
                if body is None:
                    client.request("GET", "/v1/models")
                else:
                    client.request("POST", "/v1/chat/completions", json.dumps(body, separators=(",", ":")),
                                   {"Content-Type": "application/json"})
                response = client.getresponse()
                raw = response.read().decode()
                assert response.status == status, (response.status, raw)
                if status != 200:
                    return
                if body and body.get("stream"):
                    chunks = [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
                    assert chunks and chunks.pop() == "[DONE]", raw
                    return [c for chunk in chunks for c in json.loads(chunk)["choices"]]
                return json.loads(raw)
            finally:
                client.close()

        for _ in range(3000):
            if proc.poll() is not None:
                raise RuntimeError(profile+" server exited")
            try:
                model = request()["data"][0]["id"]
                break
            except ConnectionRefusedError:
                time.sleep(.1)
        else:
            raise TimeoutError(profile+" did not start")
        messages = [dict(role="user", content="Use weather to get the current temperature in Paris.")]
        tool = weather
        if profile == "stories":
            # A story language model can demonstrate schema constraints only.
            tool = dict(type="function", function=dict(name="weather", parameters=dict(
                type="object", properties={}, additionalProperties=False)))
            messages[0]["content"] = "Weather?"
        data = dict(model=model, messages=messages, temperature=0, tools=[tool], max_tokens=96)
        if profile in ("inkling", "qwen4"):
            data["reasoning_effort"] = "none"
        if profile != "inkling":
            unknown = dict(type="function", function=dict(name="unknown"))
            request(dict(data, tool_choice=unknown), 400)
        for selection in ([choice, "auto"] if profile == "qwen3" else [choice]):
            automatic = selection == "auto"
            del messages[1:]
            first = request(dict(data, tool_choice=selection))["choices"][0]
            assert first["finish_reason"] == "tool_calls", first
            msg = first["message"]
            call, = msg["tool_calls"]
            fn = call["function"]
            assert call["type"] == "function" and fn["name"] == "weather" and call["id"], call
            assert json.loads(fn["arguments"]) == ({} if profile == "stories" else {"city": "Paris"}), call
            result = dict(role="tool", tool_call_id=call["id"], content="17 degrees Celsius.")
            if automatic:
                request(dict(data, messages=[*messages, msg, dict(result, tool_call_id="wrong")]), 400)
            messages.extend([msg, result])
            events = request(dict(data, tool_choice="auto" if automatic else "none", stream=True, max_tokens=64))
            assert events and all(not e["delta"].get("tool_calls") for e in events), events
            answer = "".join(e["delta"].get("content") or "" for e in events)
            assert answer and (profile == "stories" or "17" in answer), (events, answer)
        print(profile, "tool call and streamed follow-up passed", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=120)


if __name__ == "__main__":
    device = sys.argv[1]
    assert device in ("--cuda", "--hip", "--cpu")
    for profile in sys.argv[2:] or profiles:
        assert profile in profiles
        exercise(device, profile)
