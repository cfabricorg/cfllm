"""Deterministic comparisons for shadow replies and held-out examples."""
import ast
import json
import re

from catalog import require


INVALID = (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError,
           OverflowError, SyntaxError, UnicodeError)


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate key")
    return result


def normalized(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def schema_check(value, schema):
    """Check basic tool parameter types, required keys, enums and nested structures."""
    kinds = {str: "string", bool: "boolean", int: "integer", float: "number",
             list: "array", dict: "object", type(None): "null"}
    kind = kinds[type(value)]
    expected = schema.get("type")
    if expected:
        allowed = expected if isinstance(expected, list) else [expected]
        require(kind in allowed or (kind == "integer" and "number" in allowed), "wrong type")
    if "enum" in schema:
        require(normalized(value) in map(normalized, schema["enum"]), "unknown enum value")
    if kind == "object":
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            require(key in value and (not isinstance(value[key], str) or value[key].strip()), "missing argument")
        for key, arg in value.items():
            rule = props.get(key, schema.get("additionalProperties", True))
            require(rule is not False, "unexpected argument")
            if rule is not True:
                schema_check(arg, rule)
    elif kind == "array" and "items" in schema:
        for element in value:
            schema_check(element, schema["items"])


def function(call, tools):
    require(call["type"] == "function", "unsupported call")
    fn = call["function"]
    name, args = fn["name"], fn["arguments"]
    if isinstance(args, str):
        args = json.loads(args, object_pairs_hook=unique)
    require(isinstance(args, dict) and isinstance(name, str) and name.strip(), "invalid function")
    declarations = [t["function"] for t in tools if t.get("type") == "function"
                    and t["function"]["name"] == name]
    require(len(declarations) == 1, "unknown or ambiguous tool")
    schema_check(args, declarations[0].get("parameters", {}))
    return dict(name=name, arguments=args)


def answer(body, result, grader="auto"):
    """Return a comparable value, or None for a partial or malformed result."""
    try:
        require("error" not in result and len(result["choices"]) == 1, "expected one choice")
        choice = result["choices"][0]
        msg = choice["message"]
        require(msg.get("role", "assistant") == "assistant" and not msg.get("refusal"), "not an answer")
        calls = msg.get("tool_calls")
        selection = body.get("tool_choice")
        if selection == "required" or isinstance(selection, dict):
            require(calls, "required tool missing")
        if calls:
            require(selection != "none", "unexpected tool call")
            if isinstance(selection, dict):
                require(all(c["function"]["name"] == selection["function"]["name"] for c in calls),
                        "wrong tool")
            require(choice["finish_reason"] in ("stop", "tool_calls"), "incomplete tool call")
            return "tools", normalized([function(c, body["tools"]) for c in calls])
        text = msg["content"].strip()
        require(choice["finish_reason"] == "stop" and text and "\0" not in text, "incomplete reply")
        fmt = body.get("response_format") or {}
        if grader == "auto":
            if fmt.get("type") in ("json_object", "json_schema") or text.startswith(("{", "[")):
                grader = "json"
            elif text.startswith(("\x60\x60\x60python\n", "\x60\x60\x60py\n")):
                grader = "python"
        if grader == "json":
            parsed = json.loads(text, object_pairs_hook=unique)
            if fmt.get("type") == "json_object":
                require(isinstance(parsed, dict), "expected an object")
            if fmt.get("type") == "json_schema":
                schema_check(parsed, fmt["json_schema"]["schema"])
            return "json", normalized(parsed)
        if grader == "python":
            fenced = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", text, re.S)
            code = fenced[1] if fenced else text
            require(len(code) < 65536, "code too large")
            tree = ast.parse(code)
            require(tree.body, "empty code")
            compile(tree, "<reply>", "exec")
            return "python", ast.dump(tree)
        return "text", text
    except INVALID:
        return None


def training_row(body, result):
    """Translate OpenAI chat into the sequential call format used by train_chat."""
    tools = body.get("tools") or []
    turns = []
    ids = set()
    expected = "user"
    assistants = 0
    for m in [*body["messages"], result["choices"][0]["message"]]:
        role, text = m["role"], m.get("content") or ""
        require(isinstance(text, str) and "\0" not in text, "expected text")
        require(role == expected or (not turns and role == "system"), "unexpected role")
        turn = dict(role=role, content=text)
        calls = m.get("tool_calls")
        if calls:
            require(role == "assistant" and len(calls) == 1, "expected one sequential call")
            call = calls[0]
            key = call["id"]
            require(isinstance(key, str) and key.strip() and key not in ids, "invalid tool ID")
            ids.add(key)
            turn["tool_calls"] = [dict(id=key, type="function", function=function(call, tools))]
            expected = "tool"
        else:
            require(text.strip(), "blank turn")
            if role == "tool":
                key = m["tool_call_id"]
                require(key == turns[-1]["tool_calls"][0]["id"], "mismatched result")
                turn["tool_call_id"] = key
            expected = "assistant" if role in ("tool", "user") else "user"
        assistants += role == "assistant"
        turns.append(turn)
    require(assistants and expected != "assistant" and (expected != "tool" or assistants == 1),
            "incomplete tool trace")
    row = dict(messages=turns, stop_at_eos=True)
    if tools:
        row["tools"] = tools
    return row


class StreamReply:
    """Bounded copy of SSE data for post-response grading only."""
    def __init__(self):
        self.data = bytearray()

    def add(self, chunk):
        if self.data is not None:
            if len(self.data) + len(chunk) > 1 << 20:
                self.data = None
            else:
                self.data.extend(chunk)

    def result(self):
        if not self.data:
            return None
        try:
            content, calls = [], {}
            finish = None
            for line in self.data.splitlines():
                if not line.startswith(b"data:"):
                    continue
                value = line[5:].strip()
                if value == b"[DONE]":
                    require(finish, "missing finish reason")
                    msg = dict(role="assistant", content="".join(content))
                    if calls:
                        msg["tool_calls"] = [calls[i] for i in range(len(calls))]
                    return dict(choices=[dict(message=msg, finish_reason=finish)])
                event = json.loads(value, object_pairs_hook=unique)
                require("error" not in event, "failed stream")
                for choice in event["choices"]:
                    require(choice.get("index", 0) == 0 and not finish, "unexpected choice")
                    delta = choice.get("delta") or {}
                    require(not delta.get("refusal"), "refusal")
                    content.append(delta.get("content") or "")
                    for item in delta.get("tool_calls") or []:
                        call = calls.setdefault(item.get("index", 0), dict(
                            id="", type="function", function=dict(name="", arguments="")))
                        call["id"] += item.get("id") or ""
                        for key in ("name", "arguments"):
                            call["function"][key] += item.get("function", {}).get(key) or ""
                    finish = choice.get("finish_reason")
        except INVALID:
            return None
