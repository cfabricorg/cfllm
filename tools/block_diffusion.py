"""Local hybrid text decoder. Clean prefix states are immutable during previews."""
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open


def load_weights(root, device, dtype):
    """Stream only text tensors from the data files, never import snapshot code."""
    index = root / "model.safetensors.index.json"
    files = (set(json.loads(index.read_text())["weight_map"].values())
             if index.exists() else {"model.safetensors"})
    weights = {}
    for file in sorted(files):
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError(f"invalid shard name {file}")
        with safe_open(root / file, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                key = name.removeprefix("model.").removeprefix("language_model.")
                if not key.startswith(("layers.", "embed_tokens.", "norm.", "lm_head.")):
                    continue
                if key in weights:
                    raise ValueError(f"duplicate tensor {key}")
                weights[key] = shard.get_tensor(name).to(device=device, dtype=dtype)
    return weights


def unit(x):
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def norm(x, gain, eps, offset=1):
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return (y * (gain.float() + offset)).to(x.dtype)


def route(logits, count, mass):
    """Nucleus over the union of per-token top experts in a preview."""
    logits = logits.float()
    ids = logits.argsort(descending=True, stable=True)[:, :count]
    if mass < 1:
        chosen = logits.softmax(-1).gather(1, ids)
        totals = logits.new_zeros(logits.shape[1]).scatter_add_(0, ids.flatten(), chosen.flatten())
        order = totals.argsort(descending=True, stable=True)
        sorted_mass = totals[order]
        keep = sorted_mass.cumsum(0) - sorted_mass < mass * totals.sum()
        allowed = torch.zeros_like(keep).scatter_(0, order, keep)
        logits = logits.masked_fill(~allowed, -torch.inf)
        ids = logits.argsort(descending=True, stable=True)[:, :count]
    return ids, logits.gather(1, ids).softmax(-1)


def experts(x, ids, probs, first, down):
    # Sort once for both grouped GEMMs. Never materialize one expert per token.
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    rows = order // ids.size(1)
    inp = x[rows]
    counts = flat.new_zeros(first.size(0)).scatter_add_(0, flat, torch.ones_like(flat))
    if x.is_cuda and x.dtype == torch.bfloat16 and hasattr(torch, "_grouped_mm"):
        offsets = counts.cumsum(0, dtype=torch.int32)
        def project(v, w):
            return torch._grouped_mm(v, w.transpose(1, 2), offs=offsets)
    else:
        groups = [(i, n) for i, n in enumerate(counts.tolist()) if n]
        def project(v, w):
            pieces = v.split([n for _, n in groups])
            return torch.cat([F.linear(piece, w[i]) for piece, (i, _) in zip(pieces, groups)])
    gate, up = project(inp, first).chunk(2, -1)
    value = project((F.silu(gate.float()) * up.float()).to(x.dtype), down)
    weighted = (value.float() * probs.flatten()[order, None]).to(x.dtype)
    return torch.zeros_like(x, dtype=torch.float32).index_add_(0, rows, weighted.float()).to(x.dtype)


def local_memory(q, k, v, state, scale, bias, slope):
    # One additional softmax entry per head reads the recurrent prefix.
    n = len(q)
    q, k, v = (t.transpose(0, 1) for t in (q, k, v))
    scores = (q @ k.transpose(1, 2)) * scale.float()[:, None, None]
    prior = bias.float() + slope.float() * math.log(n / 32)
    weights = torch.cat((scores, prior[:, None, None].expand(-1, n, 1)), -1).softmax(-1)
    memory = (q @ state.transpose(1, 2)) / math.sqrt(q.size(-1))
    value = weights[..., :-1] @ v.float() + weights[..., -1:] * memory
    return value.transpose(0, 1).to(v.dtype)


def recurrence(q, k, v, state, decay, beta):
    output = []
    for qt, kt, vt, g, rate in zip(q, k, v.float(), decay, beta):
        state = state * g[:, None, None]
        err = vt - (state @ kt.unsqueeze(-1)).squeeze(-1)
        state = state + (err * rate[:, None]).unsqueeze(-1) * kt[:, None, :]
        output.append((state @ qt.unsqueeze(-1)).squeeze(-1))
    return (torch.stack(output) / math.sqrt(q.size(-1))).to(v.dtype), state


class Hybrid:
    def __init__(self, path, device):
        root = Path(path)
        config = json.loads((root / "config.json").read_text())
        self.c = c = config.get("text_config", config)
        self.clover = c["model_type"] == "clover_moe"
        if not self.clover and c["model_type"] != "qwen3_5_text":
            raise ValueError("expected Clover MoE or dense Qwen3.5 text weights")
        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.w = load_weights(root, device, dtype)
        self.head = self.w["embed_tokens.weight"] if c.get("tie_word_embeddings") else self.w["lm_head.weight"]
        if self.head.shape != (c["vocab_size"], c["hidden_size"]):
            raise ValueError("mismatched vocabulary projection")
        self.eps = c["rms_norm_eps"]
        self.mask = c.get("mask_token_id", c["vocab_size"] - 1)
        self.width = c.get("block_size", 32)
        self.adapter = {}
        self.layers = c["layer_types"]
        if len(self.layers) != c["num_hidden_layers"] or any(
                t not in ("linear_attention", "full_attention") for t in self.layers):
            raise ValueError("invalid hybrid layer configuration")
        rp = c["rope_parameters"]
        rd = int(c["head_dim"] * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1)))
        self.freq = rp["rope_theta"] ** (-torch.arange(0, rd, 2, device=device).float() / rd)

    def linear(self, x, name, preview):
        y = F.linear(x, self.w[name + ".weight"])
        if preview and name + ".A" in self.adapter:
            a, b = self.adapter[name + ".A"], self.adapter[name + ".B"]
            y = y + F.linear(F.linear(x.float(), a), b).to(x.dtype)
        return y

    def gdn(self, x, p, prev, preview):
        c, w = self.c, self.w
        heads, values = c["linear_num_key_heads"], c["linear_num_value_heads"]
        kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
        raw = self.linear(x, p+"in_proj_qkv", preview)
        kernel = w[p+"conv1d.weight"][:, 0].T
        halo = len(kernel) - 1
        if prev is None:
            history = x.new_zeros(halo, raw.size(1))
            state = x.new_zeros(values, vd, kd, dtype=torch.float32)
        else:
            history, state = prev
        window = torch.cat((history, raw))
        if preview:
            window, kernel = window.float(), kernel.float()
        value = sum((window[j:j+len(x)] * tap).float() for j, tap in enumerate(kernel))
        if preview:
            params = w if self.clover else self.adapter
            right = params[p+"conv_right_weight"][:, 0].T
            future = F.pad(raw.float(), (0, 0, 0, len(right)))
            value = value + sum(future[j:j+len(x)] * tap.float() for j, tap in enumerate(right, 1))
        q, k, v = F.silu(value).to(x.dtype).split([heads*kd, heads*kd, values*vd], -1)
        q, k = (unit(a.view(-1, heads, kd)).repeat_interleave(values//heads, 1) for a in (q, k))
        v = v.view(-1, values, vd)
        if preview:
            y = local_memory(q, k, v, state, *(params[p+"bd_softmax_"+name]
                              for name in ("logit_scale", "history_bias", "history_c")))
        else:
            dt = F.softplus(self.linear(x, p+"in_proj_a", False).float() + w[p+"dt_bias"].float())
            decay = torch.exp(-w[p+"A_log"].float().exp() * dt)
            beta = self.linear(x, p+"in_proj_b", False).sigmoid().float()
            y, state = recurrence(q, k, v, state, decay, beta)
        z = self.linear(x, p+"in_proj_z", preview).reshape_as(y)
        y = norm(y.float(), w[p+"norm.weight"], self.eps, 0) * F.silu(z.float())
        out = self.linear(y.flatten(1).to(x.dtype), p+"out_proj", preview)
        return out, None if preview else (window[-halo:].clone(), state)

    def attention(self, x, p, prev, preview, phase):
        d = self.c["head_dim"]
        q, gate = self.linear(x, p+"q_proj", preview).view(len(x), -1, 2*d).chunk(2, -1)
        k, v = (self.linear(x, p+key+"_proj", preview).view(len(x), -1, d) for key in ("k", "v"))
        cos, sin = phase
        def rotate(y, gain):
            y = norm(y, self.w[p+gain+"_norm.weight"], self.eps)
            a, b, rest = y.split((len(self.freq), len(self.freq), d-2*len(self.freq)), -1)
            return torch.cat((a*cos-b*sin, b*cos+a*sin, rest), -1).transpose(0, 1)
        q, k, v = rotate(q, "q"), rotate(k, "k"), v.transpose(0, 1)
        if prev is not None:
            k, v = (torch.cat(pair, 1) for pair in zip(prev, (k, v)))
        causal = not preview and len(x) > 1
        mask = None
        if causal and prev is not None:
            mask = torch.ones(len(x), k.size(1), dtype=torch.bool, device=x.device).tril(k.size(1)-len(x))
        y = F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask,
                    is_causal=causal and mask is None, enable_gqa=True)[0].transpose(0, 1)
        return self.linear((y * gate.sigmoid()).flatten(1), p+"o_proj", preview), (k, v)

    def mlp(self, x, p, preview):
        def dense(key):
            gate = self.linear(x, key+"gate_proj", preview)
            up = self.linear(x, key+"up_proj", preview)
            return self.linear(F.silu(gate) * up, key+"down_proj", preview)
        if not self.clover:
            return dense(p)
        c = self.c
        mass = c["moe_block_coreset_top_p"] if preview and c.get("moe_block_coreset_enabled") else 1.
        ids, probs = route(self.linear(x, p+"gate", False), c["num_experts_per_tok"], mass)
        y = experts(x, ids, probs, self.w[p+"experts.gate_up_proj"], self.w[p+"experts.down_proj"])
        if c.get("num_shared_experts", 1):
            y = y + dense(p+"shared_expert.") * self.linear(x, p+"shared_expert_gate", False).sigmoid()
        return y

    def forward(self, tokens, prefix=None, preview=False):
        start, previous = prefix or (0, [None] * len(self.layers))
        if not len(tokens) or start+len(tokens) > self.c["max_position_embeddings"]:
            raise ValueError("empty input or context exceeded")
        x = self.w["embed_tokens.weight"][tokens]
        if preview and not self.clover:
            x = x + (tokens == self.mask)[:, None] * self.adapter["mask_offset"].to(x.dtype)
        positions = torch.arange(start, start+len(x), device=x.device)
        angle = positions[:, None, None] * self.freq
        phase = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        states = []
        for i, kind in enumerate(self.layers):
            p = f"layers.{i}."
            y = norm(x, self.w[p+"input_layernorm.weight"], self.eps)
            if kind == "linear_attention":
                y, state = self.gdn(y, p+"linear_attn.", previous[i], preview)
            else:
                y, state = self.attention(y, p+"self_attn.", previous[i], preview, phase)
            x = x + y
            y = norm(x, self.w[p+"post_attention_layernorm.weight"], self.eps)
            x = x + self.mlp(y, p+"mlp.", preview)
            states.append(state)
        return norm(x, self.w["norm.weight"], self.eps), prefix if preview else (start+len(x), states)

    def commit(self, tokens, cache=None):
        for chunk in tokens.split(128):
            hidden, cache = self.forward(chunk, cache)
        return hidden, cache

    @torch.no_grad()
    def generate(self, prompt, count, width, threshold, eos, strategy="block", steps=None):
        if width < 1 or self.width % width or len(prompt) + count + width - 1 > self.c["max_position_embeddings"]:
            raise ValueError("invalid block size or insufficient remaining context")
        if not self.clover and not self.adapter and strategy != "ar":
            raise ValueError("Qwen3.5 block generation requires --adapter")
        hidden, cache = self.commit(prompt)
        output, passes = [], 0
        stops = set(eos)

        def logits(y):
            scores = F.linear(y, self.head).float()
            scores[..., self.mask] = -torch.inf
            return scores

        while len(output) < count:
            block = prompt.new_full((width,), self.mask)
            if strategy == "ar":
                chosen = logits(hidden[-1:]).argmax(-1)
            elif strategy == "spec":
                # Exact greedy verification. Keep only the matching prefix
                # plus the first correction, or one bonus on full acceptance.
                guess = logits(self.forward(block, cache, True)[0]).argmax(-1)
                trial, tentative = self.forward(guess, cache)
                target = logits(torch.cat((hidden[-1:], trial))).argmax(-1)
                passes += 2
                mismatch = (guess != target[:-1]).nonzero()
                same = int(mismatch[0, 0]) if len(mismatch) else width
                chosen = target[:same+1]
                if same == width:
                    cache = tentative
            else:
                for step in range(min(steps or width, width)):
                    scores = logits(self.forward(block, cache, True)[0])
                    passes += 1
                    conf, guess = scores.softmax(-1).max(-1)
                    conf = conf.masked_fill(block != self.mask, -1)
                    keep = conf >= threshold
                    keep[conf.argmax()] = True
                    if steps and step+1 == steps:
                        keep = block == self.mask
                    block = torch.where(keep, guess, block)
                    if not (block == self.mask).any():
                        break
                chosen = block
            for token in chosen.tolist():
                if token in stops or len(output) >= count:
                    return output, passes
                output.append(token)
            if len(output) < count:
                if strategy == "spec" and same == width:
                    chosen = chosen[-1:]
                hidden, cache = self.commit(chosen, cache)
                passes += 1
        return output, passes
