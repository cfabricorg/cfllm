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


def reservations():
    from workers import Busy
    args = Namespace(binary=binary, config=root/"etc/router.toml", check=True, supervise=True, port=None)
    r = Router(args)
    model = next(iter(r.pool.managed.values()))
    with r.pool.training(model):
        assert r.pool.pressure(model)[0]
        assert r.pool.memory()["training_mb"] == model.memory_mb
        try:
            with r.pool.training(model):
                raise AssertionError("two concurrent jobs")
        except Busy:
            pass
    assert not r.pool.pressure(model)[0]
    assert r.pool.memory()["training_mb"] is None


def grading():
    from grading import answer, training_row, StreamReply
    import json

    def reply(content, finish="stop"):
        return dict(choices=[dict(message=dict(role="assistant", content=content), finish_reason=finish)])

    assert answer({}, reply('{"x":true, "z":2}')) == answer({}, reply('{"z":2,"x":true}'))
    assert answer({}, reply('{"x":true}')) != answer({}, reply('{"x":1}'))
    assert answer({}, reply('{"x":1,"x":1}')) is None
    assert answer({}, reply("return 1"), "python") is None
    assert answer({}, reply("a = 3 # comment"), "python") == answer({}, reply("a=3"), "python")
    assert answer({}, reply("answer", "length")) is None
    tool = dict(type="function", function=dict(name="add", parameters=dict(
        type="object", required=["n"], properties=dict(n=dict(type="integer")))))
    body = dict(tools=[tool], messages=[dict(role="user", content="add")])
    call = dict(type="function", id="a", function=dict(name="add", arguments='{"n":1}'))
    result = reply(None, "tool_calls")
    result["choices"][0]["message"]["tool_calls"] = [call]
    expected = answer(body, result)
    assert expected and training_row(body, result)["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"n": 1}
    stream = StreamReply()
    for delta, reason in [(dict(tool_calls=[dict(call, function=dict(name="add",arguments='{"n":'))]), None),
                          (dict(tool_calls=[dict(function=dict(arguments="1}"))]), "tool_calls")]:
        chunk = json.dumps(dict(choices=[dict(delta=delta, finish_reason=reason)])).encode()
        stream.add(b"data: " + chunk + b"\n\n")
    assert not stream.result()
    stream.add(b"data: [DONE]\n\n")
    assert answer(body, stream.result()) == expected
    for invalid in ('{}', '{"n":true}', '{"n":'):
        call["function"]["arguments"] = invalid
        assert answer(body, result) is None


if __name__ == "__main__":
    scheduling()
    reservations()
    grading()
    print("router scheduling passed")
