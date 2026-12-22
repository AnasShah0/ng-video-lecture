"""Model code shared by train.py (pretraining) and rag.py (retrieval Q&A)."""
import math

import torch
import torch.nn as nn
from torch.nn import functional as F


def rope_tables(head_dim, T, base=10000.0):
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    freqs = torch.outer(torch.arange(T).float(), inv_freq)  # (T, hd/2)
    emb = torch.cat([freqs, freqs], dim=-1)                 # (T, hd)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, hd); rotate pairs (i, i + hd/2)
    T = x.size(2)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos[:T] + torch.cat([-x2, x1], dim=-1) * sin[:T]


def make_norm(cfg):
    return nn.RMSNorm(cfg.n_embd, eps=1e-5) if cfg.norm == 'rmsnorm' else nn.LayerNorm(cfg.n_embd)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.rope = cfg.pos == 'rope'
        if self.rope:
            cos, sin = rope_tables(cfg.n_embd // cfg.n_head, cfg.block_size)
            self.register_buffer('cos', cos, persistent=False)
            self.register_buffer('sin', sin, persistent=False)

    def forward(self, x, attn_mask=None):
        # attn_mask: optional bool (B, 1, T, T), True = may attend (used for left-padded batched generation)
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if self.rope:
            q, k = apply_rope(q, self.cos, self.sin), apply_rope(k, self.cos, self.sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=attn_mask is None, attn_mask=attn_mask,
                                           dropout_p=self.attn_dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.act = cfg.act
        if cfg.act == 'swiglu':
            hidden = cfg.mlp_hidden or 64 * round(8 * cfg.n_embd / 3 / 64)
            self.fc = nn.Linear(cfg.n_embd, 2 * hidden)  # gate and value in one matmul
        else:
            hidden = cfg.mlp_hidden or 4 * cfg.n_embd
            self.fc = nn.Linear(cfg.n_embd, hidden)
        self.proj = nn.Linear(hidden, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        h = self.fc(x)
        if self.act == 'swiglu':
            gate, val = h.chunk(2, dim=-1)
            h = F.silu(gate) * val
        else:
            h = F.gelu(h) if self.act == 'gelu' else F.relu(h)
        return self.dropout(self.proj(h))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.ln1(x), attn_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == 'learned' else None
        C = cfg.n_embd
        if cfg.arch == 'gpt':
            self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        elif cfg.arch == 'loop':
            # n_unique blocks applied in order, the whole stack repeated `loops` times
            self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_unique)])
            self.step_emb = nn.Parameter(torch.zeros(cfg.loops * cfg.n_unique, C))
        else:
            # hourglass: levels 0..K, visited down (0..K-1), bottom (K), up (K-1..0) = 2K+1 visits;
            # each visit applies n_unique blocks. Tied = the same blocks (and down/up projections) at every visit.
            K = cfg.levels
            n_visits = 2 * K + 1
            n_sets = 1 if cfg.hg_tied else n_visits
            self.blocks = nn.ModuleList([Block(cfg) for _ in range(n_sets * cfg.n_unique)])
            n_proj = 1 if cfg.hg_tied else K
            self.down = nn.ModuleList([nn.Linear(2 * C, C) for _ in range(n_proj)])  # merge 2 positions -> 1
            self.up = nn.ModuleList([nn.Linear(C, 2 * C) for _ in range(n_proj)])    # split 1 position -> 2
            self.step_emb = nn.Parameter(torch.zeros(n_visits * cfg.n_unique, C))
        self.ln_f = make_norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        if cfg.tie:
            self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)
        if cfg.init == 'nanogpt':
            for name, prm in self.named_parameters():
                if name.endswith('proj.weight'):  # attn.proj and mlp.proj write into the residual stream
                    torch.nn.init.normal_(prm, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, reduction='mean'):
        B, T = idx.shape
        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(T, device=idx.device))
        cfg = self.cfg
        if cfg.arch == 'gpt':
            for block in self.blocks:
                x = block(x)
        elif cfg.arch == 'loop':
            for s in range(cfg.loops * cfg.n_unique):
                x = self.blocks[s % cfg.n_unique](x + self.step_emb[s])
        else:
            x = self.hourglass(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1), reduction=reduction)
        return logits, loss

    def hourglass(self, x):
        cfg, K, n = self.cfg, self.cfg.levels, self.cfg.n_unique
        assert x.size(1) % (2 ** K) == 0, 'sequence length must be divisible by 2**levels'
        visit = 0

        def run(h, visit):
            base = 0 if cfg.hg_tied else visit * n
            for b in range(n):
                h = self.blocks[base + b](h + self.step_emb[visit * n + b])
            return h

        skips = []
        for lvl in range(K):
            x = run(x, visit); visit += 1
            skips.append(x)
            B, T, C = x.shape
            # causal 2x pooling (Hourglass Transformer): shift right by one so coarse position i only
            # summarizes fine positions <= 2i, which are visible to both fine positions 2i and 2i+1
            shifted = F.pad(x, (0, 0, 1, 0))[:, :T]
            x = self.down[0 if cfg.hg_tied else lvl](shifted.reshape(B, T // 2, 2 * C))
        x = run(x, visit); visit += 1
        for lvl in reversed(range(K)):
            B, Tc, C = x.shape
            x = skips[lvl] + self.up[0 if cfg.hg_tied else lvl](x).reshape(B, 2 * Tc, C)
            x = run(x, visit); visit += 1
        return x


def legacy_to_new(sd, n_layer, n_head):
    """Convert a gpt_urdu.ipynb state_dict (per-head Linear modules) to this file's layout."""
    out = {'wte.weight': sd['token_embedding_table.weight'],
           'wpe.weight': sd['position_embedding_table.weight'],
           'ln_f.weight': sd['ln_f.weight'], 'ln_f.bias': sd['ln_f.bias'],
           'lm_head.weight': sd['lm_head.weight'], 'lm_head.bias': sd['lm_head.bias']}
    for l in range(n_layer):
        b = f'blocks.{l}.'
        qkv = [torch.cat([sd[f'{b}sa.heads.{h}.{w}.weight'] for h in range(n_head)]) for w in ('query', 'key', 'value')]
        out[f'{b}attn.qkv.weight'] = torch.cat(qkv)
        for k in ('weight', 'bias'):
            out[f'{b}attn.proj.{k}'] = sd[f'{b}sa.proj.{k}']
            out[f'{b}mlp.fc.{k}'] = sd[f'{b}ffwd.net.0.{k}']
            out[f'{b}mlp.proj.{k}'] = sd[f'{b}ffwd.net.2.{k}']
            out[f'{b}ln1.{k}'] = sd[f'{b}ln1.{k}']
            out[f'{b}ln2.{k}'] = sd[f'{b}ln2.{k}']
    return out

