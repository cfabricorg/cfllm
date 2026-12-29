"""Check read, search and edit calls against a local coding server. Never execute them."""
import argparse
import json
from pathlib import Path
import statistics
import time

from support import request


FILES = [
    ("src/models/q3run.c", 42, 65, "q3_predict", "q3_predict_next"),
    ("src/models/g4run.c", 77, 93, "g4_learn_finish", "g4_commit_reply"),
    ("src/kernels/verify.chpl", 13, 39, "cf_g4_rows", "cf_verified_count"),
    ("src/train/q3tune.c", 24, 57, "q3_adapter", "q3_load_adapter"),
    ("src/models/qwen3.chpl", 54, 72, "cf_q3_rms_grad", "cf_q3_rms_backward"),
    ("src/kernels/cuda/rowgrad.c", 15, 32, "rowgrad", "row_backward"),
    ("src/models/qtoken.c", 81, 99, "q_literal", "q_encode_literal"),
    ("src/train/continuation.c", 35, 60, "cf_replay_append", "cf_replay_store"),
]


def tool(name, description, **fields):
    params = dict(type="object", properties=fields, required=list(fields))
    return dict(type="function", function=dict(name=name, description=description, parameters=params))


STRING = dict(type="string")
INTEGER = dict(type="integer")
TOOLS = [
    tool("read_file", "Read an inclusive range of lines from a repository file.",
         path=STRING, start_line=INTEGER, end_line=INTEGER),
    tool("search_code", "Find an exact string in a source file.", pattern=STRING, path=STRING),
    tool("edit_file", "Replace an exact string in one source file.",
         path=STRING, old_string=STRING, new_string=STRING),
]


def examples():
    # Keep all three tools available. Each operation has two example requests and six new ones.
    for schema in TOOLS:
        name = schema["function"]["name"]
        for i, (path, lo, hi, old, new) in enumerate(FILES):
            if name == "read_file":
                text = f"Read {path} from line {lo} to line {hi} using the provided tool."
                args = dict(path=path, start_line=lo, end_line=hi)
            elif name == "search_code":
                text = f"Find every occurrence of `{old}` in `{path}` using the provided tool."
                args = dict(pattern=old, path=path)
            else:
                text = f"In `{path}`, replace `{old}` with `{new}` using the provided tool."
                args = dict(path=path, old_string=old, new_string=new)
            prompt = dict(messages=[dict(role="user", content=text)], tools=TOOLS)
            yield i < 2, prompt, dict(name=name, arguments=args)


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def rows(path):
    with path.open() as source:
        for i, line in enumerate(source, 1):
            try:
                yield json.loads(line, object_pairs_hook=unique)
            except ValueError as exc:
                raise ValueError(f"{path} line {i} has invalid JSON") from exc


def matches(message, expected):
    calls = message.get("tool_calls", [])
    if (message.get("role") != "assistant" or message.get("content") not in ("", None)
            or len(calls) != 1 or calls[0].get("type") != "function"):
        return False
    fn = calls[0]["function"]
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args, object_pairs_hook=unique)
        except ValueError:
            return False
    want = expected["arguments"]
    return (fn.get("name") == expected["name"] and args == want
            and all(type(args[key]) is type(value) for key, value in want.items()))


def validate(path, cases):
    data = list(rows(path))
    if len(data) != len(cases):
        raise ValueError(f"expected {len(cases)} labels, got {len(data)}")
    for i, (row, (prompt, expected)) in enumerate(zip(data, cases), 1):
        messages = row["messages"]
        # Tool and property order affect the model's prompt.
        if (messages[:-1] != prompt["messages"] or json.dumps(row["tools"]) != json.dumps(prompt["tools"])
                or row.get("stop_at_eos") is not True or not matches(messages[-1], expected)):
            raise ValueError(f"{path} line {i} does not match the request and expected call {expected}")
    print(f"Checked {len(data)} teacher calls")


def report(label, results):
    seconds = sum(t for t, _, _ in results)
    tokens = sum(n for _, n, _ in results)
    hits = sum(ok for _, _, ok in results)
    median = statistics.median(t for t, _, _ in results)
    print(f"{label}  {hits}/{len(results)} correct  {tokens} tokens in {seconds:.3f} s  "
          f"{tokens/seconds:.2f} tokens/s  {median:.3f} s median", flush=True)


def complete(port, model, prompt, limit):
    body = dict(**prompt, model=model, temperature=0, max_tokens=limit)
    start = time.monotonic()
    reply = json.loads(request(port, "/v1/chat/completions", body))
    elapsed = time.monotonic() - start
    choice, = reply["choices"]
    tokens = reply["usage"]["completion_tokens"]
    if not 0 < tokens <= limit:
        raise ValueError(reply)
    return choice, elapsed, tokens


def benchmark(port, model):
    seeds, other = [], {}
    for seed, prompt, expected in examples():
        choice, elapsed, tokens = complete(port, model, prompt, 80)
        ok = choice["finish_reason"] == "tool_calls" and matches(choice["message"], expected)
        if not ok:
            print("Expected", expected, "got", choice, flush=True)
        group = seeds if seed else other.setdefault(expected["name"], [])
        group.append((elapsed, tokens, ok))
    report("Example calls", seeds)
    for name, results in other.items():
        report(name, results)
    new = [r for results in other.values() for r in results]
    report("All new calls", new)
    return all(ok for _, _, ok in seeds + new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--port", type=int, default=8183)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompts", action="store_true", help="print six requests for cfllm distill")
    mode.add_argument("--validate", type=Path, help="check the six labels before importing them")
    args = parser.parse_args()
    cases = [(p, r) for seed, p, r in examples() if seed]
    if args.prompts:
        for prompt, _ in cases:
            print(json.dumps(prompt))
    elif args.validate:
        validate(args.validate, cases)
    else:
        model = json.loads(request(args.port, "/v1/models"))["data"][0]["id"]
        print(model, flush=True)
        if not benchmark(args.port, model):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
