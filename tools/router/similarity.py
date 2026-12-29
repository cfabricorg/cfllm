"""Small, deterministic nearest-neighbor estimator for the router."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import re

# Only this vocabulary, coarse sizes and aggregate hashes go into JSONL.
VOCAB = {
    "debug": "debug fix crash error traceback exception failing broken",
    "explain": "explain describe understand why",
    "generate": "generate write create implement build",
    "review": "review critique audit",
    "test": "test tests unittest pytest",
    "translate": "translate translation",
    "summarize": "summarize summarise summary tldr",
    "math": "calculate arithmetic solve equation integral algebra",
    "read": "read open inspect show",
    "edit": "replace rename modify edit patch refactor change",
    "search": "search find grep locate",
    "weather": "weather forecast temperature",
    "plan": "plan design architecture",
    "compare": "compare difference versus",
    "extract": "extract classify parse",
}
LANGUAGES = set("python rust java javascript typescript sql bash c cpp golang swift lua ruby html css".split())
STOP = set("a an and as at by for from i in is it me of on please the this to with you".split())


def digest(text):
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).digest(), "big")


def sketch(words):
    # SimHash preserves approximate word overlap without storing token lists.
    sums = [0] * 64
    for word in words:
        bits = digest(word)
        for i in range(64):
            sums[i] += 1 if (bits >> i) & 1 else -1
    return f"{sum(1 << i for i, v in enumerate(sums) if v > 0):016x}"


@dataclass(frozen=True)
class Pattern:
    task: str
    tags: frozenset
    signature: str


def describe(task, body):
    messages = body["messages"]
    last = next((m.get("content") for m in reversed(messages)
                 if isinstance(m, dict) and m.get("role") == "user"), "")
    if isinstance(last, list):
        last = " ".join(x["text"] for x in last if isinstance(x, dict) and isinstance(x.get("text"), str))
    text = last[-8192:].casefold() if isinstance(last, str) else ""
    tokens = re.findall(r"[^\W\d_]+|\d+", text)
    words = set(tokens)
    tags = {"lang:" + lang for lang in LANGUAGES & words}
    tags.update("intent:" + name for name, vocabulary in VOCAB.items() if words.intersection(vocabulary.split()))
    if re.search(r"\d\s*[-+*/=]\s*\d", text):
        tags.add("intent:math")
    if "```" in text:
        tags.add("code")
    if "json" in words or body.get("response_format"):
        tags.add("json")
    if body.get("stream"):
        tags.add("stream")
    if body.get("tools") or any(isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls"))
                                for m in messages):
        tags.add("tools")
        tools = body.get("tools")
        if isinstance(tools, list):
            names = sorted(t["function"]["name"] for t in tools if isinstance(t, dict)
                           and isinstance(t.get("function"), dict) and isinstance(t["function"].get("name"), str))
            if names:
                tags.add(f"toolset:{digest(chr(0).join(names)):016x}")
    if any(isinstance(m, dict) and isinstance(m.get("content"), list) for m in messages):
        tags.add("multimodal")
    if any(isinstance(m, dict) and m.get("role") == "assistant" for m in messages):
        tags.add("followup")
    length = sum(len(m["content"]) for m in messages if isinstance(m, dict) and isinstance(m.get("content"), str))
    tags.add("size:" + ("short" if length < 512 else "medium" if length < 4096 else "long"))
    terms = [w if not w.isdecimal() else "#" for w in tokens[-128:] if w not in STOP]
    return Pattern(task, frozenset(tags), sketch(terms))


def features(tags):
    return {t for t in tags if t.startswith(("lang:", "intent:", "toolset:"))}


def similarity(pattern, row, terms, signature):
    if "signature" not in row:
        # A reviewed rule applies only if all of its tags are present.
        return 2 if pattern.tags.issuperset(row["tags"]) else 0
    tags = set(row["tags"])
    if tags.symmetric_difference(pattern.tags).intersection(("tools", "json", "multimodal")):
        return 0
    other = features(tags)
    if {t for t in terms if t.startswith("lang:")} != {t for t in other if t.startswith("lang:")}:
        return 0
    distance = (signature ^ int(row["signature"], 16)).bit_count()
    lexical = max(0, 1 - distance / 32)
    semantic = len(terms & other) / len(terms | other) if terms or other else 0
    if semantic < .5 and (not signature or lexical < .55):
        return 0
    shape = len(tags & pattern.tags) / len(tags | pattern.tags)
    return .2 * shape + .8 * max(lexical, semantic * .8 + lexical * .2)


@dataclass(frozen=True)
class Estimate:
    matches: int = 0
    quality: float | None = None
    latency_ms: float | None = None
    rated: bool = False

    def rank(self, load, startup, fallback):
        # Human judgments outrank ungraded transport success. Shadow agreement
        # can exclude poor matches while equal candidates compete on latency.
        grade = self.quality
        tier = 1
        if grade is not None:
            if grade < .5:
                tier = 2
            elif self.rated and grade >= .75:
                tier = 0
        delay = (self.latency_ms or fallback) * (1 + load) + startup
        return tier, delay * (1 + 4 * (1 - grade) if grade is not None else 1)


def estimate(pattern, models, rows):
    terms = features(pattern.tags)
    signature = int(pattern.signature, 16)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["task"] != pattern.task or row["model"] not in models:
            continue
        closeness = similarity(pattern, row, terms, signature)
        if closeness >= .55:
            groups[row["model"]].append((closeness, i, row))
    result = {}
    for model, matches in groups.items():
        neighbors = heapq.nlargest(24, matches)
        # Match scores and timing separately. A slow answer can still be correct.
        quality = votes = delay = times = 0
        rated = False
        for distance, _, row in neighbors:
            weight = distance ** 4
            if row.get("latency_ms") and row.get("outcome", "ok") == "ok":
                delay += row["latency_ms"] * weight
                times += weight
            if "score" in row:
                grade = row["score"]
                weight *= 4
                rated = True
            elif row.get("outcome", "ok") != "ok":
                grade = 0
            elif "agreement" in row:
                grade = row["agreement"]
            else:
                continue
            quality += grade * weight
            votes += weight
        result[model] = Estimate(len(neighbors), quality / votes if votes else None,
                                 delay / times if times else None, rated)
    return result
