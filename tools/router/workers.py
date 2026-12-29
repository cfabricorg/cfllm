"""Reservations cover an entire response, including the last streaming chunk."""
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
import os
import signal
import socket
import subprocess
import threading
import time

from catalog import Endpoint, NETWORK_ERRORS, number, read_json, require, table


class Busy(Exception):
    pass


def free_mb():
    # Dedicated CUDA memory when reported, unified memory on Thor.
    with open("/proc/meminfo") as f:
        host = next(int(line.split()[1]) // 1024 for line in f if line.startswith("MemAvailable:"))
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=2, stderr=subprocess.DEVNULL, text=True)
        return min(host, int(out.splitlines()[0]))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return host


@dataclass
class Slot:
    active: int = 0
    waiting: int = 0
    proc: subprocess.Popen | None = None
    endpoint: Endpoint | None = None
    loading: bool = False
    last: float = 0
    retry: float = 0
    crashes: int = 0
    starts: int = 0
    reload: bool = False
    seeded: bool = False
    seed_error: bool = False
    evictions: int = 0
    prefetched: bool = False
    adapter: str | None = None
    adapter_error: bool = False
    startup_ms: float = 0


class Workers:
    def __init__(self, models, binary, supervise, settings):
        table(settings, "max_loaded memory_mb min_free_mb idle_seconds start_seconds queue_seconds predict_after predict_confidence")
        self.binary = binary
        self.managed = {k: m for k, m in models.items() if supervise and m.profile}
        self.slots = {k: Slot() for k in models}
        self.changed = threading.Condition()
        self.closed = threading.Event()
        self.limit = number(settings.get("max_loaded", 64))
        self.budget = number(settings.get("memory_mb", 0), 0)
        self.reserve = number(settings.get("min_free_mb", 0), 0)
        self.idle = number(settings.get("idle_seconds", 0), 0)
        self.timeout = number(settings.get("start_seconds", 300))
        self.queue = number(settings.get("queue_seconds", 30), 0)
        self.predict_after = number(settings.get("predict_after", 0), 0, 64)
        self.confidence = number(settings.get("predict_confidence", 75), 1, 100)
        self.transitions = defaultdict(lambda: deque(maxlen=64))
        self.previous = self.predicted = None
        self.prefetches = self.hits = 0
        self.available = None
        self.seeds = {}
        self.adapters = {}
        self.training_mb = None
        self.test_worker = Slot()
        for m in self.managed.values():
            if self.budget or self.reserve:
                require(m.memory_mb, f"{m.name} needs a memory_mb estimate")
                require(not self.budget or m.memory_mb <= self.budget, f"{m.name} exceeds memory_mb")
        preload = [m for m in self.managed.values() if m.autoload]
        require(len(preload) <= self.limit and
                (not self.budget or sum(m.memory_mb for m in preload) <= self.budget),
                "autoload exceeds worker limits")

    def snapshot(self):
        with self.changed:
            return {k: dict(active=s.active, queued=s.waiting, pid=s.proc.pid if s.proc else None,
                            loading=s.loading, starts=s.starts, crashes=s.crashes, startup_ms=s.startup_ms,
                            evictions=s.evictions, seeded=s.seeded, seed_error=s.seed_error,
                            adapter=s.adapter, adapter_error=s.adapter_error,
                            reload_pending=s.reload) for k, s in self.slots.items()}

    def memory(self):
        with self.changed:
            return dict(max_loaded=self.limit, memory_mb=self.budget, min_free_mb=self.reserve,
                        estimated_loaded_mb=sum(m.memory_mb for m in self._loaded()),
                        last_free_mb=self.available, training_mb=self.training_mb,
                        prefetches=self.prefetches, prefetch_hits=self.hits)

    def completed(self, name):
        if not self.predict_after or name not in self.managed:
            return
        with self.changed:
            if self.previous:
                self.transitions[self.previous].append(name)
            self.previous = name
            recent = self.transitions[name]
            self.predicted = None
            if len(recent) >= self.predict_after:
                target, count = Counter(recent).most_common(1)[0]
                if count * 100 >= self.confidence * len(recent) and not self.slots[target].proc:
                    self.predicted = target

    def _loaded(self):
        return [m for m in self.managed.values() if self.slots[m.name].proc]

    def _fits(self, model):
        loaded = self._loaded()
        loading = sum(m.memory_mb for m in loaded if self.slots[m.name].loading)
        reserved = self.training_mb or 0
        return (len(loaded) + (self.training_mb is not None) < self.limit and
                (not self.budget or sum(m.memory_mb for m in loaded) + model.memory_mb + reserved <= self.budget)
                and (not self.reserve or (self.available is not None and
                     self.available >= self.reserve + model.memory_mb + loading + reserved)))

    def pressure(self, m):
        with self.changed:
            s = self.slots.get(m.name, Slot())
            cold = m.name in self.managed and not s.proc
            # An idle worker is replaceable. Only active reservations can
            # prevent the scheduler making room for a better model.
            blocked = s.retry > time.monotonic()
            if cold:
                busy = [x for x in self._loaded()
                        if self.slots[x.name].active or self.slots[x.name].waiting]
                blocked |= len(busy) + (self.training_mb is not None) >= self.limit or bool(self.budget and
                           m.memory_mb + (self.training_mb or 0) + sum(x.memory_mb for x in busy) > self.budget)
            return blocked, (s.active + s.waiting) / m.capacity, cold

    def startup_ms(self, m):
        with self.changed:
            return self.slots[m.name].startup_ms or 1000

    def _stop(self, s):
        proc = s.proc
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                proc.wait()
        s.proc = s.endpoint = s.adapter = None
        s.retry = 0
        s.reload = s.seeded = s.prefetched = False
        self.changed.notify_all()

    def _failed(self, s):
        self._stop(s)
        s.crashes += 1
        s.retry = time.monotonic() + min(60, 2 ** min(s.crashes - 1, 6))

    def _room(self, model, background):
        if self.reserve:
            self.available = free_mb()
        while not self._fits(model):
            idle = [self.slots[m.name] for m in self._loaded()
                    if not self.slots[m.name].active and not self.slots[m.name].waiting]
            if not idle or background:
                return False
            victim = min(idle, key=lambda s: s.last)
            victim.evictions += 1
            self._stop(victim)
            if self.reserve:
                self.available = free_mb()
        return True

    def _start(self, m, s, candidate=None):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        args = [self.binary, "-p", str(port)]
        testing = s is self.test_worker
        adapter = candidate if testing else self.adapters.get(m.name)
        if adapter:
            args.extend(["--adapter", adapter])
            s.adapter = adapter.name
        seed = None if testing else self.seeds.get(m.name)
        if seed and not s.seed_error and seed.exists() and seed.stat().st_size:
            s.seeded = True
            if m.kind == "snapshot":
                args.extend(["--no-dflash", "--no-mtp"])
            args.extend(["--learn-from", seed])
        s.endpoint = Endpoint(f"http://127.0.0.1:{port}/v1")
        s.proc = subprocess.Popen([*args, m.profile], start_new_session=True,
                                  stdin=subprocess.DEVNULL)
        s.starts += 1
        s.loading = True

    def _ready(self, m, s):
        proc, endpoint = s.proc, s.endpoint
        deadline = time.monotonic() + self.timeout
        while not self.closed.is_set() and time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with endpoint.request("models", 1) as r:
                    if r.status == 200 and any(x.get("id") == m.upstream for x in read_json(r)["data"]):
                        if proc.poll() is None:
                            return
            except NETWORK_ERRORS:
                pass
            self.closed.wait(.05)
        raise Busy("worker failed to start")

    def _wait_for_start(self, m, s):
        try:
            self._ready(m, s)
        except Busy:
            # Retry a failed student boot once without the generated draft file.
            with self.changed:
                if not s.seeded or self.closed.is_set():
                    raise
                self._stop(s)
                s.seed_error = True
                self._start(m, s)
            self._ready(m, s)

    @contextmanager
    def acquire(self, m, wait=True, background=False):
        deadline = time.monotonic() + (self.queue if wait else 0)
        with self.changed:
            s = self.slots.setdefault(m.name, Slot())
            s.waiting += 1
            start = False
            try:
                while not self.closed.is_set():
                    if not s.active and s.proc:
                        if s.proc.poll() is not None:
                            self._failed(s)
                        elif s.reload:
                            self._stop(s)
                    if s.retry > time.monotonic():
                        raise Busy("worker restarting")
                    if not s.loading and not s.reload and s.active < m.capacity:
                        if m.name not in self.managed or s.proc:
                            break
                        if self._room(m, background):
                            self._start(m, s)
                            start = True
                            break
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise Busy("worker capacity exhausted")
                    self.changed.wait(min(1, left))
                else:
                    raise Busy("shutting down")
                if not background and s.prefetched:
                    self.hits += 1
                    s.prefetched = False
                s.active += 1
            finally:
                s.waiting -= 1
        try:
            if start:
                try:
                    begin = time.monotonic()
                    self._wait_for_start(m, s)
                    s.startup_ms = 1000 * (time.monotonic() - begin)
                except Exception:
                    with self.changed:
                        s.adapter_error = s.adapter is not None
                        self._failed(s)
                    raise
                finally:
                    with self.changed:
                        s.loading = False
                        self.changed.notify_all()
            with self.changed:
                endpoint = s.endpoint if m.name in self.managed else m.endpoint
                if self.closed.is_set() or not endpoint:
                    raise Busy("shutting down")
            yield endpoint
        finally:
            with self.changed:
                s.active -= 1
                s.last = time.monotonic()
                self.changed.notify_all()

    def activate(self, name, adapter):
        with self.changed:
            self.adapters[name] = adapter
            s = self.slots[name]
            s.reload = s.proc is not None
            s.adapter_error = False
            s.retry = 0
            self.changed.notify_all()

    @contextmanager
    def training(self, model):
        with self.changed:
            if (self.closed.is_set() or self.training_mb is not None or
                    any(s.active or s.waiting for s in self.slots.values()) or not self._room(model, True)):
                raise Busy("waiting for idle training capacity")
            self.training_mb = model.memory_mb
        try:
            yield
        finally:
            with self.changed:
                self.training_mb = None
                self.changed.notify_all()

    @contextmanager
    def benchmark(self, model, adapter):
        s = self.test_worker
        with self.changed:
            if self.closed.is_set() or self.training_mb is None or s.proc:
                raise Busy("no benchmark slot")
            self._start(model, s, adapter)
            endpoint = s.endpoint
        try:
            self._ready(model, s)
            yield endpoint
        finally:
            with self.changed:
                self._stop(s)

    def reseed(self, name):
        with self.changed:
            s = self.slots[name]
            s.seed_error = False
            s.reload = s.proc is not None
            self.changed.notify_all()

    def maintain(self):
        # A crash retries independently. An eviction stays cold until requested.
        warm = {k for k, m in self.managed.items() if m.autoload}
        while not self.closed.is_set():
            now = time.monotonic()
            with self.changed:
                for name in self.managed:
                    s = self.slots[name]
                    if s.active or s.waiting:
                        warm.discard(name)
                        continue
                    if s.proc:
                        if s.proc.poll() is not None:
                            self._failed(s)
                        elif self.idle and now - s.last >= self.idle:
                            self._stop(s)
                        elif s.reload:
                            self._stop(s)
                            warm.add(name)
                    if s.retry and now >= s.retry:
                        warm.add(name)
                predicted = self.predicted
                self.predicted = None
                if predicted and not self.slots[predicted].proc:
                    warm.add(predicted)
            for name in list(warm):
                warm.remove(name)
                try:
                    with self.acquire(self.managed[name], False, True):
                        if name == predicted:
                            with self.changed:
                                self.prefetches += 1
                                self.slots[name].prefetched = True
                except (Busy, OSError):
                    pass
            self.closed.wait(.25)

    def close(self):
        self.closed.set()
        with self.changed:
            self._stop(self.test_worker)
            for name in self.managed:
                self._stop(self.slots[name])
