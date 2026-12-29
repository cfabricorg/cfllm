"""One public provider::model name per inference target."""
from contextlib import contextmanager
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
import threading
import tomllib
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
SHORTCUTS = {
    "bitnet:2b": "bitnet-2b.toml", "bonsai:8b": "bonsai-8b.toml",
    "falcon-e:1b": "falcon-e-1b.toml", "falcon-e:3b": "falcon-e-3b.toml",
    "gemma3:4b": "gpu/gemma3.toml", "llama3.1:8b": "gpu/llama3.toml",
    "qwen3:8b": "gpu/qwen3-gguf.toml", "qwen3:30b": "gpu/qwen3-moe.toml",
    "gemma4:31b": "gemma4.toml", "qwen4": "qwen4-exuo.toml",
    "inkling": "gpu/inkling-native.toml", "stories260K": "gguf.toml",
    "gpt-oss:20b": "gpu/gptoss.toml", "qwen3-8b": "gpu/qwen3.toml",
}
NATIVE = {
    "gemma4": "gemma4:31b", "snapshot": "qwen4", "qwen3": "qwen3-8b",
    "gptoss": "gpt-oss:20b", "local": "stories260K", "flash": "flash",
    "inkling": "inkling-2-mini-sq-15-abliterated",
}
MAX_REPLY = 16 << 20
NETWORK_ERRORS = (OSError, http.client.HTTPException, ValueError, RecursionError)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(obj, fields):
    require(isinstance(obj, dict), "expected a TOML table")
    extra = obj.keys() - set(fields.split())
    require(not extra, f"unknown settings {sorted(extra)}")
    return obj


def number(value, low=1, high=2**31 - 1):
    require(type(value) is int and low <= value <= high, f"expected integer {low}..{high}")
    return value


def flag(obj, name, default=False):
    value = obj.get(name, default)
    require(type(value) is bool, f"{name} must be a boolean")
    return value


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[!-~]{1,256}", value)
            and "::" not in value, "invalid model ID")
    return value


def profile_path(name, base):
    if name in SHORTCUTS:
        return ROOT / "etc" / SHORTCUTS[name]
    path = Path(name).expanduser()
    if not path.is_absolute():
        path = base / path
        if not path.exists() and name.startswith("etc/"):
            path = ROOT / name
    return path.resolve(strict=True)


@dataclass(frozen=True)
class Endpoint:
    url: str
    key_env: str = ""
    remote: bool = False

    def __post_init__(self):
        p = urlsplit(self.url)
        require(p.hostname and not p.username and p.password is None and "@" not in p.netloc
                and not p.query and not p.fragment and (p.port is None or p.port > 0)
                and (p.scheme == "https" or (p.scheme == "http" and self.loopback)),
                "expected an HTTPS or loopback HTTP provider base URL without credentials")
        require(not self.key_env or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.key_env),
                "invalid key_env")

    @property
    def local(self):
        return self.loopback and not self.remote

    @property
    def loopback(self):
        return urlsplit(self.url).hostname in ("127.0.0.1", "::1", "localhost")

    @contextmanager
    def request(self, route, timeout, body=None):
        p = urlsplit(self.url)
        cls = http.client.HTTPSConnection if p.scheme == "https" else http.client.HTTPConnection
        conn = cls(p.hostname, p.port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if self.key_env:
            key = os.getenv(self.key_env)
            require(key and "\r" not in key and "\n" not in key, "missing provider key")
            headers["Authorization"] = "Bearer " + key
        try:
            path = p.path.rstrip("/") + "/" + route
            data = None if body is None else json.dumps(body, allow_nan=False).encode()
            conn.request("GET" if body is None else "POST", path, data, headers)
            with conn.getresponse() as reply:
                yield reply
        finally:
            conn.close()


def read_json(reply):
    data = reply.read(MAX_REPLY + 1)
    require(len(data) <= MAX_REPLY, "upstream response too large")
    obj = json.loads(data)
    json.dumps(obj, allow_nan=False)
    require(isinstance(obj, dict), "expected JSON object")
    return obj


@dataclass(frozen=True)
class Model:
    name: str
    upstream: str
    endpoint: Endpoint
    auto: bool
    tools: bool
    decision_only: bool
    capacity: int
    profile: Path | None = None
    kind: str = ""
    memory_mb: int = 0
    autoload: bool = False

    def info(self):
        caps = ["decision"] if self.decision_only else ["completion", "decision"]
        if self.tools:
            caps.append("tools")
        return dict(id=self.name, object="model", owned_by=self.name.split("::")[0],
                    capabilities=caps)


class Provider:
    def __init__(self, name, config, base, port, supervise):
        require(re.fullmatch(r"[a-zA-Z0-9_.-]+", name), "invalid provider name")
        self.name = name
        self.config = table(config, "type models url key_env discover auto tools capacity autoload remote")
        self.fixed = {}
        self.found = {}
        self.error = None
        self.discover = flag(config, "discover")
        profile = config.get("type") == "cfllm" and "url" not in config
        require(config.get("type", "openai") in ("ollama", "openai", "cfllm"),
                "expected provider type openai, ollama or cfllm")
        if profile:
            require(not self.discover and "key_env" not in config and "remote" not in config, "local profiles use models only")
        else:
            self.endpoint = Endpoint(config["url"], config.get("key_env", ""), flag(config, "remote"))
            p = urlsplit(self.endpoint.url)
            require(not self.endpoint.loopback or p.port != port, "provider points to this router")
        entries = config.get("models", [])
        require(isinstance(entries, list) and (entries or self.discover), "set models or discover")
        for entry in entries:
            if isinstance(entry, str):
                entry = {"profile" if profile else "id": entry}
            table(entry, "name tools auto capacity " + ("profile memory_mb autoload port" if profile else "id decision_only"))
            options = {}
            if profile:
                path = profile_path(entry["profile"], base)
                with path.open("rb") as f:
                    settings = tomllib.load(f)
                kinds = settings.keys() & NATIVE.keys()
                require(len(kinds) == 1 and "ollama_port" not in settings.get("gptoss", {}),
                        f"{path} must configure one local inference engine")
                kind = kinds.pop()
                upstream = NATIVE[kind]
                if kind == "flash" and entry["profile"] in SHORTCUTS:
                    # Each Flash server expects "flash" on the wire. Keep
                    # individual shortcuts addressable in one provider.
                    entry = {"name": entry["profile"], **entry}
                listen = settings["inkling"] if kind == "inkling" else settings.get("server", {})
                default_port = 8183 if kind in ("flash", "snapshot") else 8181
                worker_port = number(entry.get("port", listen.get("port", default_port)), 1, 65535)
                require(supervise or worker_port != port, "worker points to this router")
                endpoint = Endpoint(f"http://127.0.0.1:{worker_port}/v1")
                if "capacity" not in entry and "capacity" not in config:
                    entry = dict(entry, capacity=listen.get("workers", 1))
                options = dict(profile=path, kind=kind, memory_mb=number(entry.get("memory_mb", 0), 0),
                               autoload=flag(entry, "autoload", flag(config, "autoload")))
            else:
                upstream = identifier(entry["id"])
                endpoint = self.endpoint
            model = self.make(upstream, endpoint, entry, **options)
            require(model.name not in self.fixed, f"duplicate {model.name}")
            self.fixed[model.name] = model

    def make(self, upstream, endpoint, entry, **kwargs):
        config = self.config | entry
        name = self.name + "::" + identifier(entry.get("name", upstream))
        decision = flag(config, "decision_only", upstream.split(":")[0] in ("tev1", "jev1", "nimble"))
        return Model(name, upstream, endpoint, flag(config, "auto", endpoint.local),
                     not decision and flag(config, "tools", kwargs.get("kind") != "local"),
                     decision, number(config.get("capacity", 1), 1, 1024), **kwargs)

    def refresh(self):
        if not self.discover:
            return
        try:
            with self.endpoint.request("models", 5) as reply:
                require(reply.status == 200, "discovery failed")
                data = read_json(reply).get("data")
            require(isinstance(data, list), "missing model list")
            updated = {}
            reserved = {m.upstream for m in self.fixed.values()}
            for item in data:
                if not isinstance(item, dict):
                    continue
                try:
                    upstream = identifier(item.get("id"))
                except ValueError:
                    continue
                if upstream in reserved:
                    continue
                caps = item.get("capabilities")
                entry = {}
                if isinstance(caps, list) and "decision" in caps:
                    entry["decision_only"] = "completion" not in caps
                model = self.make(upstream, self.endpoint, entry)
                if model.name not in self.fixed:
                    updated[model.name] = model
            self.found = updated
            self.error = None
        except NETWORK_ERRORS as e:
            # Keep the last complete catalog across discovery outages.
            self.error = type(e).__name__


class Catalog:
    def __init__(self, config, base, port, supervise):
        self.lock = threading.Lock()
        self.providers = [Provider(k, v, base, port, supervise) for k, v in config.items()]
        require(self.providers, "configure at least one [provider.NAME]")
        self.models = {k: v for p in self.providers for k, v in p.fixed.items()}
        attached = [m.endpoint for m in self.models.values() if m.profile]
        require(supervise or len(set(attached)) == len(attached),
                "profiles share a port, use separate ports or --supervise")

    def refresh(self):
        with self.lock:
            for provider in self.providers:
                provider.refresh()
            self.models = {k: v for p in self.providers for k, v in (p.found | p.fixed).items()}
            return self.errors()

    def errors(self):
        return {p.name: p.error for p in self.providers if p.error}
