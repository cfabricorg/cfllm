"""Exercise the Metal checkpoint inside a changing user message."""
import sys
from support import chat, server

with server("--metal", sys.argv[1]) as port:
    def ask(text):
        body = dict(model="flash", temperature=0, max_tokens=4, enable_thinking=False,
                    messages=[dict(role="user", content=text)])
        reply = chat(port, body)
        usage = reply["usage"]
        answer = reply["choices"][0]["message"]["content"]
        n = usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        ms = reply["timings"]["prompt_ms"]
        print(f"{n} prompt, {cached} cached, {ms:.1f} ms, {answer!r}", flush=True)
        assert reply["timings"]["prompt_n"] == n - cached
        return answer, n, cached

    def question(x):
        return "Use simple arithmetic. " * 24 + f"Answer with one digit. What is {x}+2?"

    _, n, cached = ask(question(1))
    assert cached == 0
    second, _, cached = ask(question(2))
    assert cached == n - 24
    third, _, refined = ask(question(3))
    assert n - 24 < refined < n
    fourth, _, reused = ask(question(4))
    assert reused == refined
    for x, expected in [(2, second), (3, third), (4, fourth)]:
        _, _, reset = ask("Say hi.")
        assert reset == 3
        cold, _, saved = ask(question(x))
        assert saved == 3 and expected == cold
