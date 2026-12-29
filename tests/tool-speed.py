"""Measure checked tool calls against one local, freshly started worker."""
import argparse
import http.client
import json
from pathlib import Path
import statistics
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-p", "--port", type=int, default=8181)
parser.add_argument("--weather", action="store_true", help="use the single-argument weather fixture")
parser.add_argument("--prompts", action="store_true", help="print the first two requests for cfllm distill and exit")
args = parser.parse_args()
data = Path(__file__).parent / "data"
fixture = "gemma4-weather.json" if args.weather else "gemma4-forecast.json"
template = (data / fixture).read_text()
cities = "Paris Osaka Cairo Vienna Tokyo Milan Boston London Dublin Seoul Miami Denver Athens Seattle Austin".split()

if args.prompts:
    for city in cities[:2]:
        body = json.loads(template.replace("Paris", city))
        print(json.dumps({"messages": body["messages"], "tools": body["tools"]}))
    raise SystemExit


def request(body=None):
    connection = http.client.HTTPConnection("127.0.0.1", args.port, timeout=600)
    try:
        if body is None:
            connection.request("GET", "/v1/models")
        else:
            connection.request("POST", "/v1/chat/completions", json.dumps(body),
                               {"Content-Type": "application/json"})
        response = connection.getresponse()
        text = response.read()
        if response.status != 200:
            raise RuntimeError(text)
        return json.loads(text)
    finally:
        connection.close()


def check(city, changed=False):
    expected = {"city": city}
    prompt = template.replace("Paris", city)
    if not args.weather:
        if changed:
            prompt = prompt.replace("3 days in Celsius", "4 days in Fahrenheit")
        expected.update(days=4 if changed else 3, unit="fahrenheit" if changed else "celsius")
    body = json.loads(prompt)
    body.update(model=model, temperature=0, max_tokens=72, tool_choice="auto")
    start = time.monotonic()
    result = request(body)
    elapsed = time.monotonic() - start
    choice, = result["choices"]
    call, = choice["message"]["tool_calls"]
    fn = call["function"]
    arguments = json.loads(fn["arguments"])
    tokens = result["usage"]["completion_tokens"]
    if (choice["finish_reason"] != "tool_calls" or call["type"] != "function" or
            fn["name"] != body["tools"][0]["function"]["name"] or arguments != expected or
            ("days" in arguments and type(arguments["days"]) is not int) or not 0 < tokens <= 72):
        raise ValueError(result)
    print(f"{city:10s} {elapsed:7.3f} s  {tokens:2d} tokens  {tokens/elapsed:6.2f} tokens/s", flush=True)
    return elapsed, tokens


model = request()["data"][0]["id"]
print(model, fixture)
results = [check(city) for city in cities]
# Report the first two examples separately from the other new cities.
# Keep the more demanding multi-token and multi-argument checks separate.
check("New York")
check("Cape Town", changed=True)
for label, rows in (("First two", results[:2]), ("Next 13", results[2:])):
    seconds = sum(t for t, _ in rows)
    tokens = sum(n for _, n in rows)
    median = statistics.median(t for t, _ in rows)
    print(f"{label} calls took {seconds:.3f} s for {tokens} tokens, "
          f"{tokens/seconds:.2f} tokens/s overall, {median:.3f} s median")
