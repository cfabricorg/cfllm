"""Check fresh sampling from a resident Metal worker's last prompt logits."""
import os
import sys
from tempfile import TemporaryFile
from time import perf_counter
from support import chat, server

with TemporaryFile() as log, server("--metal", sys.argv[1], stderr=log,
                                    env=dict(os.environ, CFLLM_METAL_TRACE="1")) as port:
    def ask(seed, hit, limit=1, question="Name a color.", temperature=2, top_k=16):
        body = dict(model="flash", temperature=temperature, top_k=top_k, top_p=1,
                    seed=seed, max_tokens=limit, enable_thinking=False,
                    messages=[dict(role="user", content=question)])
        offset = os.fstat(log.fileno()).st_size
        start = perf_counter()
        reply = chat(port, body)
        elapsed = (perf_counter() - start) * 1000
        data = os.pread(log.fileno(), os.fstat(log.fileno()).st_size - offset, offset)
        usage = reply["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        text = reply["choices"][0]["message"]["content"]
        print(f"{elapsed:.2f} ms, {cached}/{usage['prompt_tokens']} cached, {text!r}", flush=True)
        assert hit == (cached == usage["prompt_tokens"])
        assert hit == (b"Flash Metal prefill" not in data)
        if hit and limit == 1:
            assert b"Flash Metal " not in data
        return text

    first = ask(1, False)
    other = ask(1969, True)
    assert first != other
    full = ask(1, True, 4)
    assert full.startswith(first)
    assert ask(1969, True) == other
    changed = ask(42, True, 4, temperature=0.8, top_k=4)
    ask(1, False, question="Name a city.")
    assert ask(42, False, 4, temperature=0.8, top_k=4) == changed
    assert ask(1, True, 4) == full
