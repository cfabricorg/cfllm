"""Check Qwen3.5 Metal prefix reuse across independent chat requests."""
import sys
from support import chat, server


def ask(port, prefix, question):
    body = dict(model="flash", temperature=0, max_tokens=5, enable_thinking=False,
                messages=prefix + [{"role": "user", "content": question}])
    reply = chat(port, body)
    usage = reply["usage"]
    text = reply["choices"][0]["message"]["content"]
    tokens = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    ms = reply["timings"]["prompt_ms"]
    assert reply["timings"]["prompt_n"] == tokens - cached
    print(f"{tokens} prompt, {cached} cached, {ms:.1f} ms, {text!r}", flush=True)
    return text, tokens, cached


with server("--metal", sys.argv[1]) as port:
    def instructions(repeats, intro="Answer"):
        return [{"role": "system", "content": intro + " with only one digit. " +
                 "Use simple arithmetic. " * repeats}]

    # Cover both a boundary within a tile and one exactly at its end.
    for prefix, expected in [(instructions(24), 111), (instructions(14, "Please answer"), 72)]:
        _, _, first = ask(port, prefix, "What is 2+2?")
        warm, n, saved = ask(port, prefix, "Calculate 1+2.")
        assert first == 0 and saved == expected and n - saved == 15
        again, _, full = ask(port, prefix, "Calculate 1+2.")
        assert again == warm and full == n
        _, _, reused = ask(port, prefix, "Compute 3+3.")
        assert reused == saved
        _, _, changed = ask(port, instructions(2), "Compute 3+3.")
        assert changed == 0
        cold, _, reset = ask(port, prefix, "Calculate 1+2.")
        assert reset == 0 and warm == cold
        ask(port, [], "Hi")

    # No instructions. Only the three fixed role tokens are reusable.
    answer, _, cached = ask(port, [], "Calculate 1+2.")
    assert cached == 3
    ask(port, instructions(2), "Hi")
    cold, _, reset = ask(port, [], "Calculate 1+2.")
    assert reset == 0 and answer == cold
