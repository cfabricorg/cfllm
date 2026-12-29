"""One bounded background queue for local student comparisons."""
from collections import deque
import queue
import statistics
import threading
import time

from catalog import NETWORK_ERRORS, number, read_json, require
from grading import answer
from workers import Busy


class Shadow:
    def __init__(self, lesson, config, student):
        self.lesson = lesson
        self.student = student
        self.percent = number(config.get("shadow_percent", 0), 0, 100)
        self.minimum = number(config.get("min_checks", 8), 1, 1000)
        self.slowdown = config.get("max_slowdown", 1.25)
        require(type(self.slowdown) in (float, int) and 0 < self.slowdown <= 100, "invalid max_slowdown")
        self.results = deque(maxlen=max(32, self.minimum))
        self.credit = self.completed = self.skipped = self.errors = 0
        self.revision = self.consecutive_errors = self.revision_checks = 0

    # These methods run under lesson.lock.
    def sample(self, jobs, body, reference, elapsed, pattern):
        self.credit += self.percent
        if self.credit < 100:
            return
        self.credit -= 100
        try:
            jobs.put_nowait((self, self.revision, body, reference, elapsed, pattern))
        except queue.Full:
            self.skipped += 1

    def metrics(self):
        n = len(self.results)
        quality = sum(ok for ok, _ in self.results) / n if n else None
        ratio = statistics.median(x for _, x in self.results) if n else None
        return dict(checks=n, revision_checks=self.revision_checks, agreement=quality, median_slowdown=ratio,
                    completed=self.completed, skipped=self.skipped, errors=self.errors,
                    consecutive_errors=self.consecutive_errors)

    def approved(self):
        m = self.metrics()
        return (self.consecutive_errors < 3 and m["checks"] >= self.minimum and m["agreement"] >= self.lesson.quality and
                m["median_slowdown"] <= self.slowdown)

    def compare(self, version, body, reference, teacher_seconds, pattern):
        lesson = self.lesson
        try:
            actual, elapsed = query(lesson.pool, self.student, body, lesson.grader)
            ratio = elapsed / max(.001, teacher_seconds)
            ok = actual == reference
        except Busy:
            with lesson.lock:
                self.skipped += 1
            return
        except NETWORK_ERRORS:
            with lesson.lock:
                self.errors += 1
                if version == self.revision:
                    self.consecutive_errors += 1
            return
        with lesson.lock:
            if version != self.revision:
                self.skipped += 1
                return
            self.consecutive_errors = 0
            self.results.append((ok, ratio))
            self.completed += 1
            self.revision_checks += 1
            if pattern:
                lesson.dataset.record(pattern, self.student.name, elapsed, agreement=ok, against=lesson.teacher)


def compare_loop(pool, jobs):
    while not pool.closed.is_set():
        try:
            shadow, *args = jobs.get(timeout=.25)
        except queue.Empty:
            continue
        shadow.compare(*args)
        del args


def query(pool, model, body, grader="auto"):
    payload = dict(body, stream=False, model=model.upstream)
    payload.pop("stream_options", None)
    with pool.acquire(model, wait=False, background=True) as endpoint:
        start = time.monotonic()
        with endpoint.request("chat/completions", 60, payload) as reply:
            require(reply.status == 200, "comparison failed")
            result = read_json(reply)
        return answer(body, result, grader), time.monotonic() - start


class Comparisons:
    """Optional A/B measurements among eligible local chat backends."""
    def __init__(self, dataset, pool, jobs):
        self.data = dataset
        self.pool = pool
        self.jobs = jobs
        self.lock = threading.Lock()
        self.credit = self.next = self.completed = self.skipped = self.errors = 0

    def stats(self):
        with self.lock:
            return dict(completed=self.completed, skipped=self.skipped, errors=self.errors)

    def sample(self, pattern, body, models, chosen, result, request_id):
        if not chosen.endpoint.local or not result:
            return
        local = {m.name: m for m in models if m.endpoint.local}
        reference = local.get(self.data.reference)
        if not reference or len(local) < 2:
            return
        signature = answer(body, result)
        if signature is None:
            return
        with self.lock:
            self.credit += self.data.compare_percent
            if self.credit < 100:
                return
            self.credit -= 100
            if chosen == reference:
                others = sorted(local.keys() - {reference.name})
                second = local[others[self.next % len(others)]]
                self.next += 1
            else:
                second = reference
            try:
                self.jobs.put_nowait((self, pattern, body, chosen, second, signature, request_id))
            except queue.Full:
                self.skipped += 1

    def compare(self, pattern, body, chosen, second, signature, request_id):
        try:
            other, elapsed = query(self.pool, second, body)
        except Busy:
            with self.lock:
                self.skipped += 1
            return
        except NETWORK_ERRORS:
            with self.lock:
                self.errors += 1
            return
        if second.name == self.data.reference:
            if other is None:
                with self.lock:
                    self.skipped += 1
                return
            self.data.record(pattern, second.name, elapsed)
            self.data.annotate(request_id, agreement=int(other == signature), against=second.name)
        else:
            self.data.record(pattern, second.name, elapsed, agreement=other == signature, against=chosen.name)
        with self.lock:
            self.completed += 1
