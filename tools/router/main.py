"""Loopback HTTP catalog and routing service. Inference stays in cfllm workers."""
import argparse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
from pathlib import Path
import signal
import sqlite3
import sys
import threading
import time
import tomllib
import uuid

from catalog import Catalog, NETWORK_ERRORS, number, profile_path, read_json, require, table
from decision import score
from grading import StreamReply, answer, unique
from shadow import Comparisons, compare_loop
from learning import Lesson
from policy import History, Policy, Refused, qualified
from requests_data import Dataset
from similarity import Estimate
from workers import Busy, Workers


def valid(route, body, result):
    if "error" in result:
        return False
    if route == "systemone":
        answers = result.get("answers")
        return isinstance(answers, dict) and answers.keys() == body["questions"].keys()
    if route == "responses":
        return isinstance(result.get("output"), list)
    items = result.get("choices")
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        return False
    if route == "completions":
        return isinstance(items[0].get("text"), str)
    msg = items[0].get("message")
    return isinstance(msg, dict) and any(msg.get(k) for k in (
        "content", "tool_calls", "reasoning", "reasoning_content", "refusal"))


class Router:
    def __init__(self, args):
        self.binary = args.binary
        with args.config.open("rb") as f:
            config = table(tomllib.load(f), "server provider router workers distill")
        base = args.config.resolve().parent
        server = table(config.get("server", {}), "port max_body_bytes workers idle_seconds")
        settings = config.get("router", {})
        self.port = number(args.port if args.port is not None else server.get("port", 8180), 1, 65535)
        self.max_body = number(server.get("max_body_bytes", 4 << 20), 1, 64 << 20)
        self.limit = threading.BoundedSemaphore(number(server.get("workers", 32), 1, 256))
        self.idle = number(server.get("idle_seconds", 120), 1, 3600)
        self.timeout = number(settings.get("timeout_seconds", 300), 1, 3600)
        self.decision_timeout = number(settings.get("decision_timeout_seconds", 5), 1, 3600)
        self.interval = number(settings.get("refresh_seconds", 60), 0)
        self.catalog = Catalog(config["provider"], base, self.port, args.supervise)
        self.pool = Workers(self.catalog.models, self.binary, args.supervise, config.get("workers", {}))
        path = base / settings["history"] if "history" in settings and not args.check else None
        self.history = History(path)
        self.dataset = Dataset(settings["dataset"], base) if "dataset" in settings else None
        self.policy = Policy(settings, self.catalog, self.pool, self.history, self.dataset)

        self.comparisons = queue.Queue(maxsize=4)
        self.compare = None
        if self.dataset and self.dataset.compare_percent:
            qualified(self.dataset.reference, self.catalog)
            self.compare = Comparisons(self.dataset, self.pool, self.comparisons)
        self.lessons = {}
        for item in config.get("distill", []):
            lesson = Lesson(item, base, self.policy)
            require(lesson.task not in self.lessons and
                    all(t.student != lesson.student and t.path != lesson.path for t in self.lessons.values()),
                    "use distinct distillation tasks, students and paths")
            self.lessons[lesson.task] = lesson
            self.policy.students.add(lesson.student)

        if self.dataset:
            paths = [self.dataset.active.path, self.dataset.target.path]
            require(all(t.path.resolve() not in paths for t in self.lessons.values()),
                    "keep request routing data separate from training examples")
        self.trainers = [t.trainer for t in self.lessons.values() if t.trainer]
        require(len(self.trainers) == len({t.directory for t in self.trainers}),
                "each training rule needs its own directory")

    def classify(self, judge, payload):
        start = time.monotonic()
        try:
            with self.pool.acquire(judge, wait=False) as endpoint:
                status, result = score(self.binary, endpoint, judge, payload, self.decision_timeout)
                if status == 200:
                    choice = result["answers"]["route"]["choice"]
                    if isinstance(choice, str) and choice in payload["questions"]["route"]["criteria"]:
                        self.history.observe(judge.name, "classifier", start)
                        return choice
        except Busy:
            return None
        except (*NETWORK_ERRORS, KeyError, TypeError):
            pass
        self.history.observe(judge.name, "classifier", start, failed=True)
        return None

    def refresh(self):
        while self.interval and not self.pool.closed.wait(self.interval):
            self.catalog.refresh()

    def run(self):
        with Server(("127.0.0.1", self.port), Handler) as server:
            server.router = self
            signal.signal(signal.SIGTERM, lambda *_: self.pool.closed.set())
            signal.signal(signal.SIGINT, lambda *_: self.pool.closed.set())
            server.timeout = .2
            try:
                self.catalog.refresh()
                for trainer in self.trainers:
                    trainer.thread.start()
                if self.compare or any(t.shadow.percent for t in self.lessons.values()):
                    threading.Thread(target=compare_loop, args=(self.pool, self.comparisons), daemon=True).start()
                threading.Thread(target=self.refresh, daemon=True).start()
                threading.Thread(target=self.pool.maintain, daemon=True).start()
                print(f"cfllm router listening on http://127.0.0.1:{self.port}/v1", flush=True)
                while not self.pool.closed.is_set():
                    server.handle_request()
            finally:
                self.pool.close()
                for trainer in self.trainers:
                    if trainer.thread.is_alive():
                        trainer.thread.join(timeout=5)


class Server(ThreadingHTTPServer):
    request_queue_size = 64

    def process_request(self, request, address):
        if not self.router.limit.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Busy\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.router.limit.release()
            raise

    def process_request_thread(self, request, address):
        try:
            request.settimeout(self.router.idle)
            super().process_request_thread(request, address)
        finally:
            self.router.limit.release()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    started = False

    def log_message(self, *args):
        pass

    def begin(self, status, headers, size=None):
        self.started = True
        self.close_connection = True
        self.send_response(status)
        self.send_header("Connection", "close")
        if size is None:
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
        else:
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(size))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()

    def send(self, body, status=200, **headers):
        data = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        self.begin(status, headers, len(data))
        self.wfile.write(data)

    def error(self, code, message):
        if not self.started:
            self.send({"error": {"message": message}}, code)

    def do_GET(self):
        r = self.server.router
        if self.path == "/health":
            self.send({"gateway": "ready", "discovery_errors": r.catalog.errors()})
        elif self.path == "/v1/router/stats":
            self.send(dict(data=r.history.snapshot(), workers=r.pool.snapshot(), memory=r.pool.memory(),
                           distill=[t.stats() for t in r.lessons.values()],
                           dataset=r.dataset.stats() if r.dataset else None,
                           comparisons=r.compare.stats() if r.compare else None,
                           discovery_errors=r.catalog.errors(), history_error=r.history.error))
        elif self.path in ("/v1/models", "/api/tags"):
            data = [dict(id=name, object="model", owned_by="cfllm",
                         capabilities=["completion", "tools", "decision"]) for name in ("auto", "cfllm-auto")]
            data.extend(m.info() for m in r.catalog.models.values())
            if self.path == "/api/tags":
                self.send(dict(models=[dict(name=m["id"], model=m["id"], capabilities=m["capabilities"])
                                       for m in data]))
            else:
                self.send(dict(object="list", data=data))
        else:
            self.error(404, "unknown route")

    def read_body(self, r):
        lengths = self.headers.get_all("Content-Length", [])
        require(not self.headers.get("Transfer-Encoding") and len(lengths) == 1
                and lengths[0].isdecimal(), "expected Content-Length")
        n = int(lengths[0])
        if n > r.max_body:
            raise Refused(413, "request too large")
        if n == 0 and self.path == "/v1/router/refresh":
            return {}
        data = self.rfile.read(n)
        require(len(data) == n, "incomplete body")
        body = json.loads(data, object_pairs_hook=unique)
        require(isinstance(body, dict) and isinstance(body.get("model", "auto"), str)
                and isinstance(body.get("stream", False), bool), "invalid request")
        json.dumps(body, allow_nan=False)
        return body

    def do_POST(self):
        r = self.server.router
        try:
            body = self.read_body(r)
            if self.path == "/v1/router/refresh":
                return self.send(dict(discovery_errors=r.catalog.refresh()))
            if self.path == "/v1/router/feedback":
                report = r.history.rate(body)
                if r.dataset:
                    report["dataset_updated"] = r.dataset.rate(body["request_id"], body["score"])
                return self.send(report)
            if self.path == "/api/show":
                name = body.get("model", body.get("name"))
                if name in ("auto", "cfllm-auto"):
                    return self.send(dict(capabilities=["completion", "tools", "decision"]))
                model = r.catalog.models.get(name)
                return self.send(model.info()) if model else self.error(404, "unknown model")
            if self.path not in ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/systemone", "/v1/router/preview"):
                raise Refused(404, "unknown route")
            route = self.path[4:]
            if route in ("chat/completions", "router/preview"):
                require(isinstance(body.get("messages"), list) and body["messages"], "missing messages")
            if route == "systemone":
                require(isinstance(body.get("questions"), dict) and body["questions"] and
                        body.get("state") and not body.get("stream"), "invalid decision request")
            private = body.pop("local_only", False)
            header = self.headers.get_all("X-CFLLM-Local-Only", ["false"])
            require(type(private) is bool and len(header) == 1 and
                    header[0].lower() in ("1", "true", "0", "false"), "invalid privacy option")
            private = private or header[0].lower() in ("1", "true")
            if route == "router/preview":
                task, models, pinned, pattern, estimates = r.policy.routes(
                    "chat/completions", body, private, lambda *_: None, preview=True)
                return self.send(dict(task=task, model=models[0].name, pinned=pinned,
                                      tags=sorted(pattern.tags) if pattern else [],
                                      candidates=[dict(model=m.name, **asdict(estimates.get(m.name, Estimate())))
                                                  for m in models]))
            self.forward(r, route, body, private)
        except Refused as e:
            self.error(e.status, str(e))
        except (ValueError, RecursionError, TypeError):
            self.error(400, "invalid request")
        except OSError:
            self.close_connection = True

    def stream(self, response, headers, capture):
        require(response.status == 200 and response.headers.get_content_type() == "text/event-stream",
                "expected a stream")
        chunk = response.read1(65536)
        require(chunk, "empty stream")
        self.begin(200, headers)
        copy = StreamReply() if capture else None
        tail = b""
        while chunk:
            self.wfile.write(chunk)
            if copy:
                copy.add(chunk)
            tail = (tail + chunk)[-128:]
            chunk = response.read1(65536)
        if self.path != "/v1/responses":
            require(tail.rstrip().endswith(b"[DONE]"), "truncated stream")
        return copy.result() if copy else None

    def forward(self, r, route, body, private):
        task, models, pinned, pattern, estimates = r.policy.routes(route, body, private, r.classify)
        lesson = r.lessons.get(task) if (route == "chat/completions" and not pinned and
                                          not private and not r.policy.local_only) else None
        if lesson:
            lesson.delegate(models, body, r.catalog, estimates.get(lesson.student))
        request_id = uuid.uuid4().hex
        failure = (503, {"error": {"message": "worker unavailable or busy"}})
        for i, model in enumerate(models):
            headers = {"X-CFLLM-Backend": model.name, "X-CFLLM-Request-ID": request_id, "X-CFLLM-Task": task}
            if pattern:
                headers["X-CFLLM-Matches"] = str(estimates.get(model.name, Estimate()).matches)
            start = time.monotonic()
            try:
                with r.pool.acquire(model, wait=i == len(models) - 1) as endpoint:
                    teacher = lesson and model.name == lesson.teacher
                    compare = pattern and r.compare and not lesson
                    inference = time.monotonic()
                    if route == "systemone":
                        status, result = score(r.binary, endpoint, model, body, r.timeout)
                    else:
                        with endpoint.request(route, r.timeout, dict(body, model=model.upstream)) as response:
                            status = response.status
                            if status == 200 and body.get("stream"):
                                result = self.stream(response, headers, compare or (teacher and lesson.traces))
                                elapsed = time.monotonic() - inference
                                if not private and not r.policy.local_only:
                                    r.pool.completed(model.name)
                                if pattern:
                                    r.dataset.record(pattern, model.name, elapsed, request_id=request_id)
                                r.history.observe(model.name, task, inference, request_id=request_id)
                                if compare:
                                    r.compare.sample(pattern, body, models, model, result, request_id)
                                elif teacher and result:
                                    lesson.capture(body, result, elapsed, r.comparisons, pattern)
                                return
                            result = read_json(response)
                    if lesson and model.name == lesson.student:
                        # Reject invalid student output while it is still possible
                        # to retry the teacher without replaying a stream.
                        if status != 200 or answer(body, result, lesson.grader) is None:
                            raise ValueError("unusable student reply")
                    if status == 200 and valid(route, body, result):
                        elapsed = time.monotonic() - inference
                        if pattern:
                            r.dataset.record(pattern, model.name, elapsed, request_id=request_id)
                        # Register feedback before writing the last byte to the client.
                        r.history.observe(model.name, task, inference, request_id=request_id)
                        try:
                            self.send(result, **headers)
                        except OSError:
                            return
                        if not private and not r.policy.local_only:
                            r.pool.completed(model.name)
                        if compare:
                            r.compare.sample(pattern, body, models, model, result, request_id)
                        elif teacher:
                            lesson.capture(body, result, elapsed, r.comparisons, pattern)
                        return
                    if 400 <= status < 500 and status not in (408, 429):
                        return self.send(result, status, **headers)
                    if status >= 400:
                        failure = status, result
                    else:
                        raise ValueError("unusable reply")
            except Busy as e:
                if pinned:
                    return self.error(503, f"{model.name}: {e}")
                continue
            except NETWORK_ERRORS:
                failure = 502, {"error": {"message": "no usable response from " + model.name}}
            if pattern:
                r.dataset.record(pattern, model.name, time.monotonic() - start, outcome="failed")
            r.history.observe(model.name, task, start, failed=True)
            if self.started:
                return
        self.send(failure[1], failure[0])


def main():
    binary, command, *args = sys.argv[1:]
    parser = argparse.ArgumentParser(prog="cfllm " + command)
    if command == "serve":
        if not args:
            parser.error("expected a local profile or shortcut")
        name = args.pop(-1 if args[0].startswith("-") else 0)
        profile = profile_path(name, Path.cwd())
        os.execv(binary, [binary, *args, profile])
    parser.add_argument("config", type=Path)
    parser.add_argument("-p", "--port", type=int)
    parser.add_argument("--supervise", action="store_true", help="manage local profile processes")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="validate offline and exit")
    action.add_argument("--dataset", choices=("status", "approve"), help="manage request routing examples")
    opts = parser.parse_args(args)
    if opts.dataset:
        with opts.config.open("rb") as f:
            config = tomllib.load(f)
        require("dataset" in config.get("router", {}), "configure [router.dataset] first")
        data = Dataset(config["router"]["dataset"], opts.config.resolve().parent)
        info = dict(path=str(data.active.path))
        if data.pending:
            info["pending_path"] = str(data.pending.path)
        if opts.dataset == "approve":
            info["approved"] = data.approve()
        print(json.dumps(info | data.stats()))
        return
    opts.binary = binary
    router = Router(opts)
    if opts.check:
        print("Static models:", *router.catalog.models)
        return
    router.run()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error) as e:
        sys.exit(f"cfllm router: {e}")
