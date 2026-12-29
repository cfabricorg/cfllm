"""Greedy decoding for the local Nemotron Labs Diffusion 3B BF16 snapshot."""
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Ministral3Config
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3RotaryEmbedding, apply_rotary_pos_emb)


class Nemotron:
    def __init__(self, o, config, tokenizer, prompt):
        expected = dict(model_type="nemotron_labs_diffusion", num_hidden_layers=26,
                        vocab_size=131072, hidden_size=3072, head_dim=128,
                        num_attention_heads=32, num_key_value_heads=8,
                        intermediate_size=9216, rms_norm_eps=1e-5,
                        mask_token_id=100, eos_token_id=11, hidden_act="silu")
        if (any(config.get(k) != v for k, v in expected.items()) or
                len(tokenizer) != 131072 or tokenizer.eos_token_id != 11 or
                config["rope_parameters"]["original_max_position_embeddings"] < 8192):
            raise ValueError("expected Nemotron Labs Diffusion 3B")
        self.device = o.device
        self.mode = o.strategy
        self.width = 1 if self.mode == "ar" else o.block_size
        self.steps = min(o.steps or (8 if self.mode == "block" else 1), self.width-1)
        self.limit = o.n
        self.use_graph = not o.cpu and not o.no_graph
        self.graph = None
        self.layers = []
        dtype = torch.float32 if o.cpu else torch.bfloat16
        cap = ((prompt + o.n + self.width + 31) // 32) * 32
        with safe_open(o.model / "model.safetensors", framework="pt", device="cpu") as f:
            def weight(name, shape):
                w = f.get_tensor(name + ".weight")
                if w.shape != shape or w.dtype != torch.bfloat16:
                    raise ValueError(f"unexpected tensor {name}")
                return w.to(device=o.device, dtype=dtype)

            self.embed = weight("encoder.embed_tokens", (131072, 3072))
            self.head = weight("diffusion_head", (131072, 3072))
            self.norm = weight("encoder.norm", (3072,))
            for i in range(26):
                def layer(name, *shape):
                    return weight(f"encoder.layers.{i}." + name, shape)
                qkv = torch.cat([layer("self_attn.q_proj", 4096, 3072),
                                 layer("self_attn.k_proj", 1024, 3072),
                                 layer("self_attn.v_proj", 1024, 3072)])
                ff = torch.cat([layer("mlp.gate_proj", 9216, 3072), layer("mlp.up_proj", 9216, 3072)])
                self.layers.append((layer("input_layernorm", 3072), qkv,
                                    layer("self_attn.o_proj", 3072, 4096),
                                    layer("post_attention_layernorm", 3072),
                                    ff, layer("mlp.down_proj", 3072, 9216)))

        params = {k: config[k] for k in ("head_dim", "hidden_size", "num_attention_heads",
                                         "rope_parameters", "max_position_embeddings")}
        rope = Ministral3RotaryEmbedding(Ministral3Config(**params)).to(o.device)
        self.columns = torch.arange(cap, device=o.device)
        self.cos, self.sin = rope(self.embed, self.columns[None])
        self.cache = torch.zeros(26, 2, 1, 8, cap, 128, device=o.device, dtype=dtype)
        self.offset = torch.arange(self.width, device=o.device)
        self.cursor = torch.zeros((), dtype=torch.long, device=o.device)
        self.seed = torch.zeros_like(self.cursor)
        self.output = torch.empty_like(self.columns)

    def forward(self, ids, positions, causal, prefill=False):
        x = self.embed[ids]
        # Never read rejected positions. Draft and verification both overwrite
        # the same suffix, preserving all KV rows before the commit cursor.
        mask = self.columns <= (positions[:, None] if causal else positions[-1])
        mask = mask.view(1, 1, -1, len(self.columns))
        cos = self.cos.index_select(1, positions)
        sin = self.sin.index_select(1, positions)
        for i, (norm, qkv, out, post, ff, down) in enumerate(self.layers):
            z = F.linear(F.rms_norm(x, (3072,), norm, 1e-5), qkv)
            q, k, v = z.view(1, len(ids), 48, 128).transpose(1, 2).split([32, 8, 8], dim=1)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keys, values = self.cache[i].unbind(0)
            keys.index_copy_(2, positions, k)
            values.index_copy_(2, positions, v)
            y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, enable_gqa=True)
            x = x + F.linear(y.transpose(1, 2).reshape(len(ids), 4096), out)
            gate, up = F.linear(F.rms_norm(x, (3072,), post, 1e-5), ff).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate)*up, down)
        if prefill:
            x = x[-1:]
        scores = F.linear(F.rms_norm(x, (3072,), self.norm, 1e-5), self.head)
        scores[:, 100] = -torch.inf
        return scores

    def advance(self):
        positions = self.cursor + self.offset
        draft = torch.where(self.offset == 0, self.seed, 100)
        for i in range(self.steps):
            scores = self.forward(draft, positions, False)
            proposal = scores.argmax(dim=-1)
            holes = draft == 100
            if i+1 < self.steps:
                confidence = scores.float().softmax(-1).amax(-1).masked_fill(~holes, -1.)
                rank = confidence.argsort(descending=True, stable=True).argsort()
                remaining = self.steps-i
                holes = holes & (rank < (holes.sum()+remaining-1)//remaining)
            draft = torch.where(holes, proposal, draft)
        verified = self.forward(draft, positions, True).argmax(dim=-1)
        if self.mode == "spec":
            matches = draft[1:] == verified[:-1]
            accepted = 1 + matches.long().cumprod(0).sum()
        else:
            accepted = torch.full_like(self.cursor, self.width)
        # Rejected output is outside the returned interval. The first
        # correction becomes the next seed, even after a complete match.
        self.output.index_copy_(0, positions, draft)
        self.seed.copy_(verified.gather(0, (accepted-1).view(1))[0])
        self.cursor.add_(accepted)
        eos = ((self.offset < accepted) & (draft == 11)).any()
        return torch.stack((self.cursor, eos.long()))

    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.cursor.zero_()
                self.advance()
            self.cursor.zero_()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.status = self.advance()
        torch.cuda.current_stream().wait_stream(stream)

    def generate(self, ids):
        if self.use_graph and self.graph is None:
            self.capture()
        self.cursor.fill_(len(ids))
        self.seed.copy_(self.forward(ids, self.columns[:len(ids)], True, True).argmax())
        end, blocks = len(ids), 0
        while end < len(ids) + self.limit:
            if self.use_graph:
                self.graph.replay()
                end, stopped = self.status.tolist()
            else:
                end, stopped = self.advance().tolist()
            blocks += 1
            if stopped:
                break
        result = self.output[len(ids):min(end, len(ids)+self.limit)].tolist()
        return result, f"strategy={self.mode} blocks={blocks} passes={1+blocks*(self.steps+1)}"
