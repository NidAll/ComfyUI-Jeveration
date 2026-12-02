"""Jeveration's own modules (checkpoint prefix `jev.`): decision-token inputs, the adaLN image head, the code heads and
the dense heads. Names follow the released checkpoint. Linears are ComfyUI ops (quantized layouts, dynamic VRAM);
parameters are read through `cast_to` at the compute device."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.ldm.modules.attention as attention

from . import config as C


def cast(p, dtype, device):
    return comfy.model_management.cast_to(p, dtype=dtype, device=device)


def sinusoid(t, dim):
    """[B] -> [B, dim]: [sin, cos] at frequencies 1 ... 1/10000 (the upstream order, not ComfyUI's [cos, sin])"""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


def MLP2(n_in, n_hidden, n_out, ops, dtype, device, act=None):
    """Sequential(Linear, act, Linear): the checkpoint's `.0` / `.2` names"""
    return nn.Sequential(ops.Linear(n_in, n_hidden, dtype=dtype, device=device), act or nn.SiLU(),
                         ops.Linear(n_hidden, n_out, dtype=dtype, device=device))


class TimeMLP(nn.Module):
    def __init__(self, hidden, ops, dtype, device, dim=C.TIME_DIM):
        super().__init__()
        self.dim = dim
        self.net = MLP2(dim, hidden, hidden, ops, dtype, device)

    def forward(self, t):
        return self.net(sinusoid(t, self.dim))


class CondEmbed(nn.Module):
    def __init__(self, ops, dtype, device, dim=C.COND_DIM, freq=C.TIME_DIM):
        super().__init__()
        self.freq = freq
        self.net = MLP2(5 * freq, dim, dim, ops, dtype, device)

    def forward(self, t):
        zero, one = torch.zeros_like(t), torch.ones_like(t)
        return self.net(torch.cat([sinusoid(p, self.freq) for p in (t, zero, zero, zero, one)], 1))


def _ln(x, eps=1e-6):
    return F.layer_norm(x, (x.shape[-1],), eps=eps)


class HeadBlock(nn.Module):
    def __init__(self, width, heads, cdim, ops, dtype, device):
        super().__init__()
        self.heads = heads
        self.qkv = ops.Linear(width, 3 * width, dtype=dtype, device=device)
        self.proj = ops.Linear(width, width, dtype=dtype, device=device)
        self.mlp = MLP2(width, 4 * width, width, ops, dtype, device, act=nn.GELU(approximate="tanh"))
        self.ada = ops.Linear(cdim, 6 * width, dtype=dtype, device=device)

    def forward(self, x, mods, cdt):
        """x [B, N, W] fp32 residual stream; mods: the block's six adaLN vectors [B, 1, W] (fp32)"""
        sh1, sc1, g1, sh2, sc2, g2 = mods
        h = (_ln(x) * (1 + sc1) + sh1).to(cdt)
        a = attention.optimized_attention(*self.qkv(h).chunk(3, dim=-1), self.heads)     # bidirectional, no mask
        x = x + g1 * self.proj(a).float()
        h = (_ln(x) * (1 + sc2) + sh2).to(cdt)
        return x + g2 * self.mlp(h).float()


class ImageHead(nn.Module):
    def __init__(self, in_dim, ops, dtype, device, code_dim=C.CODE_DIM, n_tok=C.NUM_CODES, width=C.HEAD_WIDTH,
                 depth=C.HEAD_DEPTH, heads=C.HEAD_HEADS, cdim=C.COND_DIM):
        super().__init__()
        self.inp = ops.Linear(in_dim, width, dtype=dtype, device=device)
        self.zin = ops.Linear(code_dim, width, dtype=dtype, device=device)
        self.pos = nn.Parameter(torch.empty(n_tok, width, dtype=dtype, device=device))
        self.blocks = nn.ModuleList([HeadBlock(width, heads, cdim, ops, dtype, device) for _ in range(depth)])
        self.ada_f = ops.Linear(cdim, 2 * width, dtype=dtype, device=device)
        self.out = ops.Linear(width, code_dim, dtype=dtype, device=device)

    def forward(self, hq, state, c, cdt):
        """hq [B, N, hidden] decision tokens' final states, state [B, N, code_dim] fp32, c [B, cdim] fp32
        -> (projection to the code space [B, N, code_dim] fp32, features u [B, N, width] fp32)"""
        dev = hq.device
        sc = F.silu(c).to(cdt)
        x = self.inp(hq.to(cdt)).float() + self.zin(state.to(cdt)).float() + cast(self.pos, torch.float32, dev)
        for blk in self.blocks:
            mods = blk.ada(sc).float().unsqueeze(1).chunk(6, dim=-1)          # adaLN once per block and image
            x = blk(x, mods, cdt)
        shift, scale = self.ada_f(sc).float().unsqueeze(1).chunk(2, dim=-1)
        u = _ln(x) * (1 + scale) + shift
        return self.out(u.to(cdt)).float(), u


class JeverationHeads(nn.Module):
    """everything under `jev.` in the checkpoint"""

    def __init__(self, hidden, ops, dtype, device):
        super().__init__()
        d, k, n = C.CODE_DIM, C.CODEBOOK_SIZE, C.NUM_CODES
        p = lambda *s: nn.Parameter(torch.empty(*s, dtype=dtype, device=device), requires_grad=False)   # noqa: E731
        self.z_in = ops.Linear(d, hidden, dtype=dtype, device=device)
        self.z_pos = p(n, hidden)
        self.mask_emb = p(d)
        self.t_mlp = TimeMLP(hidden, ops, dtype, device)
        self.h_mlp = TimeMLP(hidden, ops, dtype, device)
        self.cond = CondEmbed(ops, dtype, device)
        self.head = ImageHead(hidden, ops, dtype, device)
        self.code_head = ops.Linear(d, k, dtype=dtype, device=device)
        self.code_wide = ops.Linear(C.HEAD_WIDTH, k, dtype=dtype, device=device)
        gh, gw = (s // C.DENSE_CELL for s in C.DENSE_INPUT_HW)
        self.dense_grid = (gh, gw)
        win = 2 * C.DENSE_SUB
        self.dense_queries = p(gh * gw, hidden)
        self.dense_q_vis = ops.Linear(hidden, hidden, dtype=dtype, device=device)
        self.dense_heads = nn.ModuleDict({t: MLP2(hidden, C.DENSE_HEAD_WIDTH, win * win * C.DENSE_CHANNELS[t], ops, dtype, device)
                                          for t in C.DENSE_TASKS})
        self.lat_mean = p(d)
        self.lat_std = p(d)
        self.codebook = p(k, d)

    # ---- image decisions -----------------------------------------------------------------------------------------------
    def codebook_std(self, device):
        """the codebook standardised by the code statistics, fp32 [K, C] (the codebook is stored fp16, as trained)"""
        cb = cast(self.codebook, torch.float32, device)
        return (cb - cast(self.lat_mean, torch.float32, device)) / cast(self.lat_std, torch.float32, device)

    def decision_inputs(self, state, t, dtype):
        """random state [B, N, C] fp32 + masked share t [B] -> decision-token embeddings [B, N, hidden] in `dtype`"""
        dev = state.device
        tc = (self.t_mlp(t) + self.h_mlp(torch.zeros_like(t)))[:, None].float()
        return (self.z_in(state).float() + cast(self.z_pos, torch.float32, dev) + tc).to(dtype)

    def code_logits(self, hq, state, t, cdt):
        """decision tokens' final states [B, N, hidden] -> code logits [B, N, K] fp32 (the logit heads run in fp32)"""
        proj, u = self.head(hq, state, self.cond(t).float(), cdt)
        return self.code_head(proj).float() + self.code_wide(u).float()

    # ---- dense decisions -------------------------------------------------------------------------------------------------
    def dense_inputs(self, vis, dtype):
        """visual tokens [B, gh*gw, hidden] -> spatial queries [B, gh*gw, hidden]"""
        q = cast(self.dense_queries, torch.float32, vis.device).unsqueeze(0) + self.dense_q_vis(vis.float()).float()
        return q.to(dtype)

    def dense_readout(self, task, hq):
        """queries' final states [B, gh*gw, hidden] -> raw map [B, C, gh*8, gw*8] fp32"""
        gh, gw = self.dense_grid
        return assemble(self.dense_heads[task](hq.float()).float(), gh, gw, C.DENSE_SUB, C.DENSE_CHANNELS[task])


def assemble(o, gh, gw, p, c):
    """queries' outputs [n, gh*gw, w*w*c], w = 2p -> maps [n, c, gh*p, gw*p], tent-weighted overlap-add"""
    n, w = o.shape[0], 2 * p
    t = 1.0 - (torch.arange(w, device=o.device, dtype=torch.float32) + 0.5 - p).abs() / p
    win = (t[:, None] * t[None, :]).flatten()
    x = o.float().view(n, gh * gw, w, w, c).permute(0, 4, 2, 3, 1).reshape(n, c * w * w, gh * gw)
    wt = win.repeat(c).view(1, c * w * w, 1)
    kw = dict(output_size=(gh * p, gw * p), kernel_size=w, stride=p, padding=p // 2)
    return F.fold(x * wt, **kw) / F.fold(wt.expand(1, -1, gh * gw), **kw)
