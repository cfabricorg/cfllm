"""Integration with local Qwen4 and OVERTONE weights on coherent CUDA."""
import math
import struct
import subprocess


def frame(reset, *ids):
    return struct.pack(f"={len(ids)+2}i", reset, len(ids), *ids)


tokens = [43, 78, 99, 851, 34, 32]
data = frame(1, *tokens[:4]) + frame(0, *tokens[3:]) + frame(1, *tokens)
out = subprocess.check_output(["./cfllm", "diffusion", "overtone-features", "4", "tiled"], input=data)
size = 3*2048*4
assert len(out) == 3*size
assert all(math.isfinite(x) for x in memoryview(out).cast("f"))
assert out[:size] != out[size:2*size]
assert out[size:2*size] == out[2*size:], "preview mutated committed Qwen4 prefix"
print("Incremental and full-prefix OVERTONE training features match exactly")
