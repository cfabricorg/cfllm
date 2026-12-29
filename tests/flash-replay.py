"""Check completed greedy replies and Metal submissions on a resident worker."""
import os
import sys
from tempfile import TemporaryFile
from time import perf_counter
from support import chat, server


with TemporaryFile() as log, server("--metal", sys.argv[1], stderr=log,
                                    env=dict(os.environ, CFLLM_METAL_TRACE="1")) as port:
    def ask(limit, replay=False, stream=False, temperature=0, question="Reply with exactly: blue moon"):
        body = dict(model="flash", temperature=temperature, max_tokens=limit, stream=stream,
                    enable_thinking=False, messages=[dict(role="user", content=question)])
        offset = os.fstat(log.fileno()).st_size
        start = perf_counter()
        reply = chat(port, body)
        elapsed = (perf_counter() - start) * 1000
        data = os.pread(log.fileno(), os.fstat(log.fileno()).st_size - offset, offset)
        count = data.count(b"Flash Metal ")
        if stream:
            text = "".join(c["delta"].get("content") or "" for c in reply)
            finish = reply[-1]["finish_reason"]
        else:
            choice = reply["choices"][0]
            text, finish = choice["message"]["content"], choice["finish_reason"]
        print(f"{elapsed:.2f} ms, {count} Metal batches, {finish}, {text!r}", flush=True)
        assert (count == 0) == replay
        return text, finish

    partial, end = ask(1)
    assert end == "length"
    full, end = ask(16)
    assert end == "stop" and full.startswith(partial) and full != partial
    assert ask(16, replay=True, stream=True) == (full, "stop")
    assert ask(1, replay=True) == (partial, "length")
    assert ask(16, replay=True) == (full, "stop")
    ask(3, temperature=0.5)
    assert ask(16) == (full, "stop")
    digit = "What is 2+2? Answer with one digit."
    assert ask(4, question=digit) == ("4", "stop")
    assert ask(4, question=digit, replay=True, stream=True) == ("4", "stop")
