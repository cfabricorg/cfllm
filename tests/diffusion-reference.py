"""Independent autograd check of the native CPU denoising loss and updates."""
from pathlib import Path
import re
import os
import subprocess
import sys
import tempfile
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from diffusion_train import Denoiser


class Random:
    def __init__(self, seed):
        self.seed = seed

    def draw(self):
        self.seed = (1664525 * self.seed + 1013904223) % 2**32
        return self.seed

    def uniform(self):
        return (self.draw() >> 8) / 2**24


def check(root, width, layers, length):
    model = Denoiser(width, layers, length)
    rng = Random(42)
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim == 2:
                u = torch.tensor([rng.uniform() for _ in range(param.numel())])
                param.copy_(((u-.5)*.069282032).view_as(param))
    text = root / "train"
    data = b"One test for gradient accumulation, rotation and masking."
    text.write_bytes(data)
    output = root / str(width)
    batch, steps = 4, 3
    result = subprocess.run(["./cfllm", "diffusion", "train", text, output, "--dim", str(width),
                             "--layers", str(layers), "-n", str(length), "--steps", str(steps),
                             "--batch", str(batch)], text=True, capture_output=True, check=True)
    actual = load_file(output)
    losses = list(map(float, re.findall(r"train_loss=([0-9.]+)", result.stderr)))
    assert len(losses) == steps
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    for expected in losses:
        opt.zero_grad()
        ids, times, masks = [], [], []
        for _ in range(batch):
            start = rng.draw() % (len(data)-length+1)
            ids.append([i-32 for i in data[start:start+length]])
            t = (.001 + .999 * torch.tensor(rng.uniform())).item()
            times.append(t)
            masks.append([rng.uniform() < t for _ in range(length)])
        loss = model.loss(torch.tensor(ids), torch.tensor(times), torch.tensor(masks))
        assert abs(loss.item()-expected) < 2e-5, (loss.item(), expected)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    ref = model.state_dict()
    assert ref.keys() == actual.keys()
    for name in ref:
        delta = (actual[name]-ref[name]).abs()
        assert delta.mean() < 5e-7 and delta.max() < 5e-5, (name, delta.mean(), delta.max())
    print(f"Native {width} x {layers} losses and AdamW updates agree with autograd")


torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as work:
    check(Path(work), 32, 1, 7)
    check(Path(work), 128, 2, 13)

    if "--cuda" in sys.argv:
        os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
        train = Path(work) / "uniform"
        train.write_bytes(b"x" * 256)
        model = Path(work) / "gpu.safetensors"
        result = subprocess.run(["./cfllm", "diffusion", "train", train, model, "--cuda",
                                 "--dim", "32", "--layers", "1", "--steps", "60", "-n", "8",
                                 "--eval", train], capture_output=True, text=True, check=True)
        a, b = map(float, re.findall(r"eval_loss=([0-9.]+)", result.stderr))
        assert a > 3 and b < 1.6
        got = subprocess.check_output(["./cfllm", "diffusion", "run", model, "x", "-n", "8", "-q"])
        assert got == b"xxxxxxxx\n"
        print("CUDA graph training and native checkpoint round trip passed")
