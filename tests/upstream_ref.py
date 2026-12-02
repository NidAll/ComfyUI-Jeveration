"""The upstream math the runtime must reproduce, trimmed for tests (no checkpoint loading, sizes as arguments).

Adapted from github.com/Carol-lyh/Jeveration @ cf74be3 (`jeveration/heads.py`, `dense.py`, `tokenizer.py`,
`backbone.py`) and its vendored TA-TiTok `modeling/modules/blocks.py` (Bytedance, Apache-2.0). See NOTICE.
"""
import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- jeveration/heads.py ---------------------------------------------------------------------------------------------
def sinusoid(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class TimeMLP(nn.Module):
    def __init__(self, hidden, dim=256):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t):
        return self.net(sinusoid(t, self.dim))


class CondEmbed(nn.Module):
    def __init__(self, dim=512, freq=256):
        super().__init__()
        self.freq = freq
        self.net = nn.Sequential(nn.Linear(5 * freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        zero, one = torch.zeros_like(t), torch.ones_like(t)
        return self.net(torch.cat([sinusoid(p, self.freq) for p in (t, zero, zero, zero, one)], 1))


class HeadBlock(nn.Module):
    def __init__(self, width, heads, cdim, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.n2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_ratio * width), nn.GELU(approximate="tanh"), nn.Linear(mlp_ratio * width, width))
        self.ada = nn.Linear(cdim, 6 * width)

    def forward(self, x, c):
        b, n, w = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(c)).unsqueeze(1).chunk(6, dim=-1)
        h = self.n1(x) * (1 + sc1) + sh1
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + g1 * self.proj(a.transpose(1, 2).reshape(b, n, w))
        h = self.n2(x) * (1 + sc2) + sh2
        return x + g2 * self.mlp(h)


class ImageHead(nn.Module):
    def __init__(self, in_dim, code_dim, n_tok, width, depth, heads, cdim):
        super().__init__()
        self.inp = nn.Linear(in_dim, width)
        self.zin = nn.Linear(code_dim, width)
        self.pos = nn.Parameter(torch.zeros(n_tok, width))
        self.blocks = nn.ModuleList([HeadBlock(width, heads, cdim) for _ in range(depth)])
        self.nf = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada_f = nn.Linear(cdim, 2 * width)
        self.out = nn.Linear(width, code_dim)

    def forward(self, hq, state, c):
        x = self.inp(hq) + self.zin(state) + self.pos
        for blk in self.blocks:
            x = blk(x, c)
        sh, sc = self.ada_f(F.silu(c)).unsqueeze(1).chunk(2, dim=-1)
        u = self.nf(x) * (1 + sc) + sh
        return self.out(u), u


# ---- jeveration/dense.py ---------------------------------------------------------------------------------------------
def assemble(o, gh, gw, p, c):
    n = o.shape[0]
    w = 2 * p
    t = 1.0 - (torch.arange(w, device=o.device, dtype=torch.float32) + 0.5 - p).abs() / p
    win = (t[:, None] * t[None, :]).flatten()
    x = o.float().view(n, gh * gw, w, w, c).permute(0, 4, 2, 3, 1).reshape(n, c * w * w, gh * gw)
    wt = win.repeat(c).view(1, c * w * w, 1)
    kw = dict(output_size=(gh * p, gw * p), kernel_size=w, stride=p, padding=p // 2)
    return F.fold(x * wt, **kw) / F.fold(wt.expand(1, -1, gh * gw), **kw)


# ---- TA-TiTok decoder (blocks.py) and Jeveration's SourceDecoder (tokenizer.py) ---------------------------------------
class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(d_model, d_model * 4)), ("gelu", nn.GELU()),
                                              ("c_proj", nn.Linear(d_model * 4, d_model))]))

    def forward(self, x):
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class TATiTokDecoder(nn.Module):
    def __init__(self, width, layers, heads, patch, size, n_codes, code_dim, text_dim=768, text_len=77):
        super().__init__()
        self.width, self.num_layers, self.patch_size, self.grid_size = width, layers, patch, size // patch
        self.num_latent_tokens = n_codes
        s = width ** -0.5
        self.decoder_embed = nn.Linear(code_dim, width)
        self.class_embedding = nn.Parameter(s * torch.randn(1, width))
        self.positional_embedding = nn.Parameter(s * torch.randn(self.grid_size ** 2 + 1, width))
        self.mask_token = nn.Parameter(s * torch.randn(1, 1, width))
        self.latent_token_positional_embedding = nn.Parameter(s * torch.randn(n_codes, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Conv2d(width, patch * patch * 3, 1, padding=0, bias=True))
        self.conv_out = nn.Conv2d(3, 3, 3, padding=1, bias=True)
        self.text_guidance_proj = nn.Linear(text_dim, width)
        self.text_guidance_positional_embedding = nn.Parameter(s * torch.randn(text_len, width))

    def _ffn(self, x):
        y = self.ffn(x)
        b, _, h, w = y.shape
        p = self.patch_size                    # einops: 'b (p1 p2 c) h w -> b c (h p1) (w p2)'
        return y.view(b, p, p, 3, h, w).permute(0, 3, 4, 1, 5, 2).reshape(b, 3, h * p, w * p)

    def _tokens(self, z_quantized, text_guidance):
        n, c, h, w = z_quantized.shape
        x = self.decoder_embed(z_quantized.reshape(n, c * h, w).permute(0, 2, 1))
        mask_tokens = self.mask_token.repeat(n, self.grid_size ** 2, 1).to(x.dtype)
        mask_tokens = torch.cat([self.class_embedding.unsqueeze(0).expand(n, -1, -1).to(mask_tokens.dtype), mask_tokens], 1)
        mask_tokens = mask_tokens + self.positional_embedding.to(mask_tokens.dtype)
        x = x + self.latent_token_positional_embedding[:x.shape[1]]
        x = torch.cat([mask_tokens, x], dim=1)
        tg = self.text_guidance_proj(text_guidance) + self.text_guidance_positional_embedding
        return self.ln_pre(torch.cat([x, tg], dim=1)).permute(1, 0, 2)

    def _out(self, x, n):
        x = self.ln_post(x.permute(1, 0, 2)[:, 1:1 + self.grid_size ** 2])
        x = x.permute(0, 2, 1).reshape(n, self.width, self.grid_size, self.grid_size)
        return self.conv_out(self._ffn(x.contiguous()))

    def forward(self, z_quantized, text_guidance):
        x = self._tokens(z_quantized, text_guidance)
        for blk in self.transformer:
            x = blk(x)
        return self._out(x, z_quantized.shape[0])


class SourceDecoder(TATiTokDecoder):
    def __init__(self, *args, n_tasks=4, gate_every=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.cond_gate_every = gate_every
        self.cond_in = nn.Sequential(nn.Conv2d(3, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(),
                                     nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, self.width, 2, 2))
        self.cond_task = nn.Embedding(n_tasks + 1, self.width)
        gates = nn.ModuleList()
        for _ in range(len(range(gate_every - 1, self.num_layers, gate_every))):
            m = nn.Module()
            m.gx, m.gc, m.proj = nn.Linear(self.width, 1), nn.Linear(self.width, 1), nn.Linear(self.width, self.width)
            gates.append(m)
        self.cond_gates = gates

    def forward(self, z_quantized, text_guidance, cond, task):
        ce = self.cond_in(cond.contiguous()).flatten(2).transpose(1, 2)
        ce = (ce + self.cond_task(task).unsqueeze(1)).transpose(0, 1)
        x = self._tokens(z_quantized, text_guidance)
        g2, k = self.grid_size ** 2, 0
        for i in range(self.num_layers):
            x_in = x
            x = self.transformer[i](x)
            if (i + 1) % self.cond_gate_every == 0:
                m = self.cond_gates[k]
                k += 1
                sx = torch.sigmoid(m.gx(x_in[1:1 + g2]))
                sc = torch.sigmoid(m.gc(ce))
                hq = x[1:1 + g2] * (1 - sx) + sc * m.proj(ce)
                x = torch.cat([x[:1], hq.to(x.dtype), x[1 + g2:]], 0)
        return self._out(x, z_quantized.shape[0])
