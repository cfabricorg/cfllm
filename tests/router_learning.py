"""Router scheduling, grading and promotion checks without model downloads."""
from argparse import Namespace
from pathlib import Path
import sys
import time

from support import binary, root

sys.path.insert(0, str(root/"tools/router"))
from main import Router


def scheduling():
    args = Namespace(binary=binary, config=root/"etc/router.toml", check=True, supervise=True, port=None)
    r = Router(args)
    r.policy.tasks["coding"]["match"] = "code"
    g, q = "local::gemma4:31b", "local::qwen4"
    body = dict(messages=[dict(role="user", content="write code")])

    def pick():
        return r.policy.routes("chat/completions", body, False, None)[1][0].name

    assert pick() == q
    resident = r.pool.slots[g]
    resident.proc = object()
    assert pick() == g
    for name, seconds in [(g, 5), (q, 1)]:
        r.history.observe(name, "coding", time.monotonic()-seconds, request_id=name)
    r.pool.slots[q].startup_ms = 5000
    assert pick() == g
    r.pool.slots[q].startup_ms = 500
    assert pick() == q
    r.pool.slots[q].startup_ms = 5000
    r.history.rate(dict(request_id=g, score=.1))
    assert pick() == q
    resident.active = 1
    assert pick() == g


if __name__ == "__main__":
    scheduling()
    print("router scheduling passed")
