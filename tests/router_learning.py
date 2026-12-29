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
    assert not answer(dict(body, tool_choice="required"), reply("no tool"))
    assert not answer(dict(body, tool_choice="none"), result)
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


def training():
    import json
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    def row(prompt, label):
        return json.dumps(dict(messages=[dict(role="user",content=prompt),
                                         dict(role="assistant",content=label)])) + "\n"

    with TemporaryDirectory() as d:
        folder = Path(d)
        args = Namespace(binary=binary, config=folder/"router.toml", check=True, supervise=True, port=None)
        args.config.write_text('''[provider.local]
type="cfllm"
models=["gemma4:31b","qwen3-8b"]
[[distill]]
teacher="local::gemma4:31b"
student="local::qwen3-8b"
path="examples.jsonl"
batch=1
shadow_percent=100
min_checks=2
[distill.train]
validation="valid.jsonl"
directory="private"
''')
        examples = folder/"examples.jsonl"
        examples.write_text(row("two", "2") + row("three", "3") + row("four", "4"))
        examples.chmod(0o600)
        (folder/"valid.jsonl").write_text(row("one", "1"))

        def trainer():
            return Router(args).lessons["chat"].trainer

        job = trainer()
        metrics = dict(loss=2, exact_turns=1, exact_call_turns=0)
        improved = dict(metrics, loss=1)

        def command(verb, *args):
            if verb == "tune":
                assert b'"one"' not in args[2].read_bytes()
                args[3].write_bytes(b"test adapter")
                return {}
            assert verb == "eval"
            return dict(base=metrics, adapter=improved)

        # The candidate must beat the prior adapter and preserve each held-out answer.
        with patch.object(job, "command", side_effect=command), patch.object(
                job, "benchmark", side_effect=[([True], 1), ([False], .8),
                                               ([True], 1), ([True], 3),
                                               ([True], 1), ([True], 1)]):
            job.fit(1)
            assert job.state["rejected"] == 1 and not job.active()
            job.fit(2)
            assert job.state["rejected"] == 2 and not job.active()
            job.fit(3)
            assert job.active().read_bytes() == b"test adapter"
            assert job.active().stat().st_mode & 0o777 == 0o600
        assert trainer().active() == job.active()
        # A long run can reach the configured cap even with a short regression window.
        job.lesson.shadow.results.extend([(True, .8)] * 100)
        job.lesson.shadow.revision_checks = 100
        assert job.lesson.share() == job.lesson.maximum
        job.lesson.shadow.results.clear()
        assert job.pool.adapters[job.model.name] == job.active()
        job.lesson.shadow.results.extend([(True, 1), (False, 1)])
        assert job.rollback() and not job.active()
        assert not trainer().active() and job.state["rollbacks"] == 1
        assert job.lesson.shadow.revision_checks == 0
        assert job.state["last_rollback"]["reason"] == "agreement"
        assert job.state["last_rollback"]["agreement"] == .5
        examples.write_text(row("one", "wrong"))
        try:
            trainer()
        except ValueError as e:
            assert "overlap" in str(e)
        else:
            raise AssertionError("validation overlap allowed")


if __name__ == "__main__":
    scheduling()
    reservations()
    grading()
    training()
    print("router scheduling, automatic grading, promotion and rollback passed")
