#!/usr/bin/env python3
"""Check CUDA continuation across a partial tile, a stop and fresh sockets."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from support import events, request, server


turns = [
    "Write a Python function to find the first unique element in a list. Include a short example.",
    "Answer with one word. What is the capital of Italy?",
    "Which country is that in?",
]


def chat(draft):
    command = ["./cfllm", "--json", "--timings", "--cuda", "-n", "48",
               "--dflash" if draft else "--no-dflash", "chat", "etc/qwen4-exuo.toml"]
    lines = turns + ["/clear", turns[-1], "/bye"]
    output = subprocess.check_output(command, input="\n".join(lines)+"\n", text=True)
    rows = [json.loads(line) for line in output.splitlines()]
    assert len(rows) == 4
    return [r["content"] for r in rows], [r["timings"] for r in rows]


def check_prefixes(port):
    def ask(question, instructions="", seed=42, temperature=.6):
        messages = []
        if instructions:
            messages.extend([dict(role="system", content="Keep answers brief."),
                             dict(role="developer", content=instructions)])
        messages.append(dict(role="user", content=question))
        body = dict(model="qwen4", messages=messages, temperature=temperature, top_p=.95,
                    top_k=20, seed=seed, max_tokens=8, enable_thinking=False)
        reply = json.loads(request(port, "/v1/chat/completions", body))
        usage = reply["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        assert cached + reply["timings"]["prompt_n"] == usage["prompt_tokens"]
        return reply["choices"], cached, usage["prompt_tokens"]

    # A new first question can reuse the template and user role marker,
    # regardless of how its first few words tokenize.
    assert ask("Define photosynthesis.")[1] == 16
    assert ask("Who painted Guernica?")[1] == 16

    instructions = "Use this list of colors. " + "red green blue " * 56
    assert ask("Which color is first?", instructions)[1] == 0
    assert ask("How many distinct colors are there?", instructions)[1] >= 128
    assert ask("Which color is first?", "Edited. " + instructions)[1] == 0

    # Keep a long user prompt across unrelated short chats, while still
    # evaluating the final prediction and sampling with this request's seed.
    document = instructions + "Which color is last?"
    cold, cached, size = ask(document)
    assert cached == 0
    weather = "Describe a rainy day in a new city."
    greedy, _, weather_size = ask(weather, temperature=0)
    italy, _, italy_size = ask("What is the capital of Italy?")
    warm, cached, _ = ask(document)
    assert cached == size and warm == cold, (cached, size, cold, warm)
    assert ask(weather, temperature=0) == (greedy, weather_size, weather_size)
    assert ask("What is the capital of Italy?") == (italy, italy_size, italy_size)
    # A sampled retry can reject the greedy draft. Compare with the
    # same seed after both short slots have been evicted.
    sampled, cached, _ = ask(weather, seed=7, temperature=1.5)
    assert cached == weather_size and sampled != greedy
    ask("Give an example of a metal.")
    ask("Name a mammal.")
    fresh, cached, _ = ask(weather, seed=7, temperature=1.5)
    assert cached == 0 and sampled == fresh
    assert ask("Edited. " + document)[1] == 0


def http_chat(draft, expected, timings):
    with server("--cuda", "--dflash" if draft else "--no-dflash", "etc/qwen4-exuo.toml") as port:
        messages = []
        for i, prompt in enumerate(turns):
            messages.append(dict(role="user", content=prompt))
            body = dict(model="qwen4", messages=messages, temperature=0, max_tokens=48)
            if i == 1:
                body.update(stream=True, stream_options={"include_usage": True})
            raw = request(port, "/v1/chat/completions", body)
            if i == 1:
                chunks = events(raw)
                reply = chunks[-1]
                text = "".join(choice["delta"].get("content", "")
                               for chunk in chunks for choice in chunk["choices"])
            else:
                reply = json.loads(raw)
                text = reply["choices"][0]["message"]["content"]
            usage = reply["usage"]
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            # Only the packed DFlash2 server warms the default header.
            expected_cache = 16 if draft and i == 0 else timings[i]["cached_n"]
            assert cached == expected_cache, usage
            assert cached + reply["timings"]["prompt_n"] == usage["prompt_tokens"]
            assert usage["completion_tokens"] == timings[i]["generated"]
            assert text == expected[i], text
            messages.append(dict(role="assistant", content=text))
        check_prefixes(port)


def check_warmup():
    questions = ["Name a bird.", "What is a rainbow?", "How does rain form?", "Name a mammal."]

    def ask(question):
        body = dict(model="qwen4", messages=[dict(role="user", content=question)],
                    temperature=0, max_tokens=8, enable_thinking=False)
        reply = json.loads(request(port, "/v1/chat/completions", body))
        cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
        return reply["choices"], cached

    with server("--no-warmup", "-j", "1", "etc/qwen4-exuo.toml") as port:
        cold = list(map(ask, questions))
        assert cold[0][1] == 0
    with server("--warmup", "-j", "4", "etc/qwen4-exuo.toml") as port:
        with ThreadPoolExecutor(max_workers=4) as pool:
            warm = list(pool.map(ask, questions))
        assert warm == [(choices, 16) for choices, _ in cold], (cold, warm)


check_warmup()
reference, plain = chat(False)
text, speculative = chat(True)
assert text == reference
assert speculative[0]["draft"] == "dflash2"
for timing in (plain, speculative):
    assert timing[0]["generated"] == 48
    assert timing[1]["generated"] < 48
    assert timing[3]["cached_n"] == 0
    for i in (1, 2):
        prev = timing[i-1]
        processed = prev["prompt_n"] + prev["cached_n"] + prev["generated"]
        assert timing[i]["cached_n"] == processed - (i == 1), timing
http_chat(False, reference, plain)
http_chat(True, reference, speculative)
print("CUDA and DFlash2 terminal, HTTP and SSE chat reuse agree after length and EOS stops")
