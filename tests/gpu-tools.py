"""One real OpenAI function call and a streamed follow-up per local profile."""
from functools import partial
import json
import sys
from support import chat, request as http, root, server

profiles = ("stories", "qwen3", "qwen4", "gemma4", "gptoss", "inkling")
weather = json.loads((root / "tests/data/gemma4-weather.json").read_text())["tools"][0]
choice = dict(type="function", function=dict(name="weather"))


def exercise(device, profile):
    print("Testing", profile, device, flush=True)
    with server(device, root/"etc/gpu"/(profile+".toml")) as port:
        request = partial(chat, port)
        model = json.loads(http(port, "/v1/models"))["data"][0]["id"]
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


if __name__ == "__main__":
    device = sys.argv[1]
    assert device in ("--cuda", "--hip", "--cpu")
    for profile in sys.argv[2:] or profiles:
        assert profile in profiles
        exercise(device, profile)
