"""Optional CUDA MDLM pretraining with native CFLLM checkpoint layout."""
import argparse
from pathlib import Path
import sys
import time

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from safetensors.torch import save
except ImportError as exc:
    raise SystemExit(f"CUDA pretraining needs PyTorch and safetensors in python3 ({exc})")

VOCAB = 98


def frequencies(width):
    return 10000. ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)


def norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head = min(width, 64)
        ff = ((8 * width // 3 + 31) // 32) * 32
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(width, width * 3, False),
                                       proj=nn.Linear(width, width, False)))
        self.ffn = nn.ModuleDict(dict(w1=nn.Linear(width, ff, False),
                                      w2=nn.Linear(width, ff, False),
                                      w3=nn.Linear(ff, width, False)))

    def forward(self, x, cos, sin):
        def rotate(y):
            a, b = y.chunk(2, dim=-1)
            return torch.cat((a*cos - b*sin, b*cos + a*sin), dim=-1)

        b, n, d = x.shape
        qkv = self.attn.qkv(norm(x)).view(b, n, 3, d // self.head, self.head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attn = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
        x = x + self.attn.proj(attn.transpose(1, 2).reshape(b, n, d))
        z = norm(x)
        return x + self.ffn.w3(F.silu(self.ffn.w1(z)) * self.ffn.w2(z))


class Denoiser(nn.Module):
    def __init__(self, width, layers, length):
        super().__init__()
        self.embed = nn.Embedding(VOCAB + 1, width)
        self.head = nn.Linear(width, VOCAB, False)
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width) for _ in range(layers))
        for p in self.parameters():
            if p.ndim == 1:
                nn.init.zeros_(p)
            else:
                nn.init.uniform_(p, -.034641016, .034641016)
        angle = torch.arange(length)[:, None] * frequencies(min(64, width))
        self.register_buffer("cos", angle.cos().float(), persistent=False)
        self.register_buffer("sin", angle.sin().float(), persistent=False)
        self.register_buffer("freq", 1000 * frequencies(width), persistent=False)

    def forward(self, ids, t):
        a = t[:, None] * self.freq
        bias = self.time_mlp(torch.cat((a.cos(), a.sin()), -1).float())
        x = self.embed(ids) + bias[:, None]
        dtype = torch.bfloat16 if x.is_cuda else x.dtype
        cos, sin = self.cos.to(dtype), self.sin.to(dtype)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.head(norm(x))

    def loss(self, ids, t, mask):
        logits = self(ids.masked_fill(mask, VOCAB), t)
        ce = F.cross_entropy(logits.flatten(0, 1), ids.flatten(), reduction="none")
        return (ce.view_as(ids) * mask / t[:, None]).mean()


def corpus(path, length):
    if not length <= path.stat().st_size <= 1024**3:
        raise ValueError(f"{path} needs {length} to 1073741824 bytes")
    table = bytes(i - 32 if 32 <= i < 127 else {10: 95, 9: 96, 13: 97}.get(i, 255)
                  for i in range(256))
    data = bytearray(path.read_bytes().translate(table))
    if 255 in data:
        raise ValueError(f"unsupported ASCII byte at {path} offset {data.index(255)}")
    return torch.frombuffer(data, dtype=torch.uint8).to("cuda")


def train(o):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA pretraining requires PyTorch with BF16 support")
    if o.output.exists():
        raise FileExistsError(o.output)
    torch.manual_seed(o.seed)
    data = corpus(o.text, o.n)
    model = Denoiser(o.dim, o.layers, o.n).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=o.lr, fused=True, capturable=True)
    offsets = torch.arange(o.n, device="cuda")

    def batch(text, size, rng=None):
        def uniform(n):
            return torch.rand(n, device="cuda", generator=rng)
        starts = torch.randint(len(text)-o.n+1, (size, 1), device="cuda", generator=rng)
        ids = text[starts + offsets].long()
        t = .001 + .999 * uniform(size)
        return ids, t, uniform(ids.shape) < t[:, None]

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss(*batch(data, o.batch))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        return loss.detach()

    @torch.no_grad()
    def evaluate(i):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = model.loss(*dev).item()
        print(f"step={i} eval_loss={value:.6f}", file=sys.stderr)

    size = sum(p.numel() for p in model.parameters())
    print(f"MDLM CUDA params={size} context={o.n} batch={o.batch}", file=sys.stderr)
    if o.eval:
        dev = batch(corpus(o.eval, o.n), 32, torch.Generator(device="cuda").manual_seed(21991))
        evaluate(0)
    # Three real updates warm up the optimizer and SDPA on a side stream.
    # Capture records the next update. Only replay executes its device work.
    interval = max(1, o.steps // 10)
    total = torch.zeros((), device="cuda")
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    start = time.perf_counter()
    last = 0
    with torch.cuda.stream(stream):
        for i in range(1, o.steps+1):
            if i <= 3:
                loss = step()
            else:
                if i == 4:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        loss = step()
                graph.replay()
            total.add_(loss)
            if i % interval == 0 or i == o.steps:
                avg = total.item() / (i-last)
                if not 0 <= avg < float("inf"):
                    raise ValueError("nonfinite training loss")
                elapsed = time.perf_counter() - start
                print(f"step={i} train_loss={avg:.6f} tokens/s={i*o.batch*o.n/elapsed:.2f}", file=sys.stderr)
                total.zero_()
                last = i
    stream.synchronize()
    if o.eval:
        evaluate(o.steps)
    if not torch.stack([p.isfinite().all() for p in model.parameters()]).all().item():
        raise ValueError("nonfinite checkpoint")
    checkpoint = save(model.state_dict())
    f = o.output.open("xb")
    try:
        with f:
            f.write(checkpoint)
    except BaseException:
        o.output.unlink()
        raise


def main(args):
    p = argparse.ArgumentParser(prog="cfllm diffusion train --cuda", allow_abbrev=False)
    p.add_argument("text", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--eval", type=Path)
    p.add_argument("--cuda", action="store_true", required=True)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("-n", type=int, default=32)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=.001)
    o = p.parse_args(args)
    if (o.dim not in [32, *range(64, 385, 64)] or not 1 <= o.layers <= 12 or
            not 1 <= o.n <= 256 or not 1 <= o.batch <= 256 or not 1 <= o.steps <= 10_000_000 or
            not 0 <= o.seed < 2**31 or not 1e-8 <= o.lr <= .1):
        p.error("invalid training configuration")
    try:
        train(o)
    except (ValueError, RuntimeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main(sys.argv[4:])
