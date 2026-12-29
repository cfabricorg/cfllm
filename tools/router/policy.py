"""Model selection uses task-scoped observations. Only aggregates go to disk."""
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass
import re
import sqlite3
import threading
import time

from catalog import flag, identifier, require, table
from similarity import Estimate, describe, estimate


class Refused(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass
class Record:
    calls: int = 0
    failures: int = 0
    latency_ms: float = 0
    ratings: int = 0
    quality: float = 0


class History:
    def __init__(self, path=None):
        self.lock = threading.Lock()
        self.pending = OrderedDict()
        self.retry = {}
        self.records = defaultdict(Record)
        self.db = None
        self.error = False
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path, check_same_thread=False, timeout=.2)
            self.db.execute("""CREATE TABLE IF NOT EXISTS routes(
                model TEXT, task TEXT, calls INTEGER, failures INTEGER,
                latency_ms REAL, ratings INTEGER, quality REAL, PRIMARY KEY(model,task))""")
            for model, task, *row in self.db.execute("SELECT * FROM routes"):
                self.records[model, task] = Record(*row)

    def save(self, key, record):
        if self.db:
            try:
                with self.db:
                    self.db.execute("INSERT OR REPLACE INTO routes VALUES(?,?,?,?,?,?,?)",
                                    (*key, *asdict(record).values()))
            except sqlite3.Error:
                self.error = True

    def observe(self, model, task, start, failed=False, request_id=None):
        key = (model, task)
        elapsed = (time.monotonic() - start) * 1000
        with self.lock:
            r = self.records[key]
            r.calls += 1
            if failed:
                r.failures += 1
                self.retry[model] = time.monotonic() + 10
            else:
                self.retry.pop(model, None)
                r.latency_ms = .75 * r.latency_ms + .25 * elapsed if r.latency_ms else elapsed
                if request_id:
                    self.pending[request_id] = key
                    if len(self.pending) > 4096:
                        self.pending.popitem(last=False)
            self.save(key, r)

    def rate(self, body):
        score = body.get("score")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise Refused(400, "expected score between zero and one")
        with self.lock:
            key = self.pending.pop(body.get("request_id"), None)
            if not key:
                raise Refused(404, "unknown or already rated request")
            r = self.records[key]
            r.ratings += 1
            r.quality += (score - r.quality) / r.ratings
            self.save(key, r)
            return dict(model=key[0], task=key[1], quality=r.quality, ratings=r.ratings)

    def snapshot(self):
        with self.lock:
            return [dict(model=k[0], task=k[1], **asdict(r)) for k, r in self.records.items()]


def task_name(name):
    require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", name), "invalid task name")
    return name


def qualified(name, catalog):
    provider, sep, model = name.partition("::")
    require(sep and identifier(model) and any(p.name == provider and
            (p.discover or name in p.fixed) for p in catalog.providers), f"unknown model {name}")
    return name


def needs_tools(body):
    return body.get("tools") or any(isinstance(m, dict) and (m.get("tool_calls") or m.get("role") == "tool")
                                    for m in body.get("messages", []))


def last_user(body):
    for message in reversed(body.get("messages", [])):
        if isinstance(message, dict) and message.get("role") == "user":
            text = message.get("content")
            return text if isinstance(text, str) else ""
    return ""


class Policy:
    def __init__(self, config, catalog, pool, history, dataset=None):
        table(config, "strategy default decision tasks local_only auto_remote refresh_seconds "
                      "timeout_seconds history decision_timeout_seconds dataset")
        self.strategy = config.get("strategy", "adaptive")
        require(self.strategy in ("adaptive", "priority", "round_robin"), "invalid strategy")
        self.dataset = dataset
        require(not dataset or self.strategy == "adaptive", "request datasets require adaptive routing")
        self.default = qualified(config["default"], catalog) if "default" in config else None
        self.decision = qualified(config["decision"], catalog) if "decision" in config else None
        self.local_only = flag(config, "local_only")
        self.auto_remote = flag(config, "auto_remote")
        self.tasks = {}
        self.students = set()
        self.turn = defaultdict(int)
        self.catalog = catalog
        self.pool = pool
        self.history = history
        for t in config.get("tasks", []):
            table(t, "name description models match")
            name = task_name(t["name"])
            require(name not in self.tasks and name not in ("decision", "classifier"),
                    "duplicate or reserved task name")
            require(isinstance(t["models"], list) and t["models"], "expected task models")
            require(isinstance(t.get("match", ""), str) and isinstance(t.get("description", ""), str),
                    "expected task match and description strings")
            for model in t["models"]:
                qualified(model, catalog)
            self.tasks[name] = t
        require(len(self.tasks) <= 25, "too many decision tasks")

    def allowed(self, model, private):
        return model.endpoint.local or (not private and not self.local_only)

    def classify(self, body, models, private, classify):
        text = last_user(body)
        for name, t in self.tasks.items():
            if t.get("match") and t["match"].casefold() in text.casefold():
                return name
        judge = models.get(self.decision)
        criteria = {name: t["description"] for name, t in self.tasks.items() if t.get("description")}
        if text and judge and self.allowed(judge, private) and (judge.endpoint.local or self.auto_remote) and criteria:
            choices = {f"t{i}": name for i, name in enumerate(criteria)}
            options = {k: criteria[name] for k, name in choices.items()}
            options["other"] = "Other requests"
            payload = dict(state=text[-4096:], questions=dict(route=dict(
                type="choice", instructions="Classify the user request by task.", criteria=options)))
            selected = choices.get(classify(judge, payload))
            if selected:
                return selected
        return "tools" if needs_tools(body) else "chat"

    def routes(self, route, body, private, classify, *, preview=False):
        models = self.catalog.models
        decision = route == "systemone"
        alias = body.get("model", "auto")
        pinned = alias not in ("auto", "cfllm-auto")
        if pinned:
            model = models.get(alias)
            if not model:
                raise Refused(404, "unknown provider::model")
            if not self.allowed(model, private):
                raise Refused(403, "this request is local only")
            if not decision and model.decision_only:
                raise Refused(400, "use /v1/systemone for a decision model")
            task = "decision" if decision else route
            if route == "chat/completions":
                task = "tools" if needs_tools(body) else "chat"
            return task, [model], True, None, {}
        if decision:
            task = "decision"
        elif preview and "task" in body:
            task = body["task"]
            if task not in ("chat", "tools") and task not in self.tasks:
                raise Refused(400, "unknown preview task")
        elif route == "chat/completions":
            task = self.classify(body, models, private, classify)
        else:
            task = route
        preferred = self.decision if decision else self.default
        names = self.tasks.get(task, {}).get("models", [preferred, *models])
        pool = []
        tools = route == "chat/completions" and needs_tools(body)
        for name in dict.fromkeys(names):
            m = models.get(name)
            if not m or not self.allowed(m, private) or (not m.endpoint.local and not self.auto_remote):
                continue
            if decision:
                if name != preferred and (not m.auto or m.name in self.students):
                    continue
            elif m.name in self.students or not m.auto or m.decision_only or (tools and not m.tools):
                continue
            pool.append(m)
        if not pool:
            raise Refused(503, "no eligible model available")
        pattern, estimates = None, {}
        learned = self.dataset is not None and route == "chat/completions"
        if learned and not (private or self.local_only):
            pattern = describe(task, body)
            candidates = {m.name for m in pool} | self.students
            estimates = estimate(pattern, candidates, self.dataset.records())
        delays = [estimates[m.name].latency_ms for m in pool if m.name in estimates and estimates[m.name].latency_ms]
        # An unmeasured model should not inherit the speed of a fast but
        # incorrect peer and silently displace the measured reference.
        fallback = max(delays, default=1)
        pressure = {m.name: self.pool.pressure(m) for m in pool}
        startup = {m.name: self.pool.startup_ms(m) for m in pool if pressure[m.name][2]}
        with self.history.lock:
            turn = self.turn[task]
            if not preview:
                self.turn[task] += 1
            if self.strategy == "round_robin":
                offset = turn % len(pool)
                pool = pool[offset:] + pool[:offset]
            now = time.monotonic()

            def rank(m):
                unavailable, load, cold = pressure[m.name]
                failed = self.history.retry.get(m.name, 0) > now
                priority = (0 if m.name == preferred else 1 if m.decision_only else 2) if decision else 0
                if self.strategy != "adaptive":
                    return failed, priority, load >= 1
                if learned:
                    # File edits and deletions must also remove their influence.
                    # Keep task-wide history for monitoring and transient cooldowns.
                    e = estimates.get(m.name, Estimate())
                    tier, cost = e.rank(load, startup.get(m.name, 0), fallback)
                    return failed, priority, unavailable, load >= 1, tier, cold and not e.matches, cost, not e.matches
                r = self.history.records.get((m.name, task), Record())
                delay = (r.latency_ms or 1) * (1 + load) + startup.get(m.name, 0)
                penalty = 1 + (1 - r.quality) * 4 if r.ratings else 1
                return (failed, priority, unavailable, load >= 1, r.ratings > 0 and r.quality < .5,
                        cold and not r.calls, delay * penalty)
            pool.sort(key=rank)
        return task, pool, False, pattern, estimates
