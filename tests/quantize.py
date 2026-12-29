"""Small independent GGUF fixtures for the offline K-block converter."""
import io
from pathlib import Path
import struct
import subprocess
import tempfile


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def string(text):
    return pack("Q", len(text)) + text.encode()


def make(path, x=1.0, overlap=False, kind=0):
    meta = string("general.architecture") + pack("I", 8) + string("test")
    meta += string("general.alignment") + pack("II", 4, 64)
    data = b"GGUF" + pack("IQQ", 3, 3, 2) + meta
    data += string("norm.weight") + pack("IQIQ", 1, 4, 0, 0 if overlap else 2048)
    data += string("a.weight") + pack("IQQIQ", 2, 256, 2, kind, 0)
    data += string("small.weight") + pack("IQQIQ", 2, 3, 2, 0, 2112)
    path.write_bytes(data + bytes(-len(data) % 64) + pack("512f", *([x, -x] * 256))
                     + bytes(range(64)) + bytes(range(24)))


def check(path, kind, stride, file_type):
    f = io.BytesIO(path.read_bytes())

    def read(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    def name():
        return f.read(read("Q")[0]).decode()

    assert read("4sIQQ") == (b"GGUF", 3, 3, 4)
    meta = {}
    for i in range(4):
        k = name()
        meta[k] = name() if read("I")[0] == 8 else read("I")[0]
    assert meta == {"general.architecture": "test", "general.alignment": 64,
                    "general.quantization_version": 2, "general.file_type": file_type}
    tensors = {}
    for i in range(3):
        k = name()
        dims = read("Q" * read("I")[0])
        tensors[k] = (dims, *read("IQ"))
    payload = f.getvalue()[(f.tell() + 63) // 64 * 64:]
    pad = (2 * stride + 63) // 64 * 64
    assert tensors == {"a.weight": ((256, 2), kind, 0), "norm.weight": ((4,), 0, pad),
                       "small.weight": ((3, 2), 0, pad + 64)}
    assert payload[pad:pad + 16] == bytes(range(16))
    assert payload[pad + 64:] == bytes(range(24))
    assert payload[:stride] == payload[stride:stride * 2] and any(payload[:stride])


def run(*args, ok=True):
    result = subprocess.run(["./cfllm", "quantize", *args], capture_output=True)
    assert (result.returncode == 0) == ok, (args, result.stderr)


with tempfile.TemporaryDirectory() as d:
    src, four, six, out = [Path(d) / f"{n}.gguf" for n in ("in", "four", "six", "out")]
    make(src)
    original = src.read_bytes()
    run(src, "--dry-run")
    run(src, src, ok=False)
    run(src, four)
    assert src.read_bytes() == original
    check(four, 12, 144, 14)
    run(four, six, "q6_k")
    check(six, 14, 210, 18)
    run(src, six, ok=False)
    check(six, 14, 210, 18)
    for args in [dict(overlap=True), dict(kind=999), dict(x=float("nan"))]:
        make(src, **args)
        run(src, out, ok=False)
        assert not out.exists()
    src.write_bytes(original[:-1])
    run(src, out, ok=False)
    assert not out.exists()
print("GGUF conversion, metadata, alignment and invalid inputs passed")
