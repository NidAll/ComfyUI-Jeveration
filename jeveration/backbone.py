"""Incremental forward over ComfyUI's native Qwen3.5 layers.

The backbone runs in steps that continue from a cached state:

    prefix      causal step (prompt, or chat head + visual tokens + instruction)       -> state
    decisions   bidirectional step (128 decision tokens or 432 dense queries)           -> hidden states

Full-attention layers keep their keys/values; Gated DeltaNet layers keep their conv window and recurrent state. A
bidirectional step needs no mask: its tokens see the whole cached prefix and each other, which is exactly the
reference's block mask, and the DeltaNet layers stay causal recurrences as in the reference. A prefix computed once
serves every seed of a batch and, for dense prediction, every task.

The native modules do all the math (`GatedAttention.forward`, `torch_chunk_gated_delta_rule`, `MLP`, `RMSNorm`,
the conv1d, the fused qkv/qkvz projections); only the DeltaNet's carried state is threaded through here, because the
native prefill path starts from an empty state.
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_prefetch
from comfy.ldm.modules.attention import optimized_attention_for_device
from comfy.text_encoders.qwen35 import torch_chunk_gated_delta_rule


@dataclass
class BackboneState:
    """carried state after the tokens seen so far; tensors are never written in place, so a state can branch"""
    attn: dict = field(default_factory=dict)     # layer -> (key, value)  [B, kv heads, L, D] (after norm + RoPE)
    conv: dict = field(default_factory=dict)     # layer -> conv window    [B, conv dim, kernel - 1]
    rec: dict = field(default_factory=dict)      # layer -> recurrent state [B, heads, dk, dv] fp32
    length: int = 0                              # tokens consumed

    @property
    def batch(self):
        for d in (self.attn, self.conv):
            for v in d.values():
                return (v[0] if isinstance(v, tuple) else v).shape[0]
        return 1

    def expand(self, batch):
        """a batch-1 state -> the same state for `batch` rows (views, no copy)"""
        if batch == self.batch:
            return self
        assert self.batch == 1, f"cannot expand a batch-{self.batch} state"
        ex = lambda t: t.expand(batch, *t.shape[1:])       # noqa: E731
        return BackboneState({i: (ex(k), ex(v)) for i, (k, v) in self.attn.items()},
                             {i: ex(c) for i, c in self.conv.items()}, {i: ex(r) for i, r in self.rec.items()}, self.length)


class _AttnCache:
    """the `past_key_value` that `GatedAttention.forward` appends to on a non-decode step"""

    def __init__(self, key=None, value=None):
        self.key, self.value = key, value

    def append(self, xk, xv):
        if self.key is not None:
            b = xk.shape[0]
            xk = torch.cat([self.key.expand(b, *self.key.shape[1:]), xk], 2)
            xv = torch.cat([self.value.expand(b, *self.value.shape[1:]), xv], 2)
        self.key, self.value = xk, xv
        return xk, xv


def deltanet_step(attn, x, conv_state=None, rec_state=None):
    """`GatedDeltaNet` over x [B, L, H] continuing from (conv window, recurrent state) -> (out, conv window, state)"""
    b, n, _ = x.shape
    qkvz = attn.combined_qkvz.forward(x)
    if qkvz is NotImplemented:
        proj, z = attn.in_proj_qkv(x), attn.in_proj_z(x)
    else:
        proj, z = qkvz.split((attn.key_dim * 2 + attn.value_dim, attn.value_dim), dim=-1)
    beta = attn.in_proj_b(x).sigmoid()
    a = attn.in_proj_a(x)

    k = attn.conv_kernel_size
    mixed = proj.transpose(1, 2)                                                   # [B, C, L]
    prev = conv_state if conv_state is not None else mixed.new_zeros(b, mixed.shape[1], k - 1)
    full = torch.cat([prev.to(mixed.dtype).expand(b, -1, -1), mixed], -1)          # [B, C, k - 1 + L]
    # the native conv pads k - 1 on both sides: outputs k-1 ... k-2+L are the windows ending at the new tokens
    mixed = F.silu(attn.conv1d(full)[:, :, k - 1:k - 1 + n]).transpose(1, 2)
    new_conv = full[:, :, -(k - 1):]

    q, kk, v = mixed.split([attn.key_dim, attn.key_dim, attn.value_dim], dim=-1)
    g_decay = -comfy.model_management.cast_to_device(attn.A_log, x.device, torch.float32).exp()
    dt_bias = comfy.model_management.cast_to_device(attn.dt_bias, x.device, torch.float32)
    g = g_decay * F.softplus(a.float() + dt_bias)
    q = q.reshape(b, n, attn.num_key_heads, attn.key_head_dim)
    kk = kk.reshape(b, n, attn.num_key_heads, attn.key_head_dim)
    v = v.reshape(b, n, attn.num_value_heads, attn.value_head_dim)
    if attn.num_value_heads != attn.num_key_heads:
        rep = attn.num_value_heads // attn.num_key_heads
        q, kk = q.repeat_interleave(rep, dim=2), kk.repeat_interleave(rep, dim=2)
    init = None if rec_state is None else rec_state.expand(b, *rec_state.shape[1:]).contiguous()
    out, state = torch_chunk_gated_delta_rule(q, kk, v, g=g, beta=beta, initial_state=init, output_final_state=True)
    out = attn.norm(out.reshape(-1, attn.value_head_dim), z.reshape(-1, attn.value_head_dim))
    return attn.out_proj(out.reshape(b, n, -1)), new_conv, state


def causal_mask(n_new, n_past, dtype, device):
    """additive [n_new, n_past + n_new]: a new token sees the cache and the new tokens up to itself"""
    m = torch.full((n_new, n_past + n_new), torch.finfo(dtype).min / 4, dtype=dtype, device=device)
    return m.triu_(n_past + 1)


def text_positions(start, n, device):
    """[3, n]: a text run, the same position on the temporal / height / width rotary axes"""
    return (start + torch.arange(n, device=device)).view(1, -1).expand(3, -1)


def backbone_step(lm, x, pos, state, causal):
    """Run the native transformer `lm` (Qwen35Transformer) over the embeddings x [B, L, H] at rotary positions pos
    [3, L], continuing `state`. causal: a prefix step; else the L tokens attend to each other in both directions in the
    full-attention layers. -> (final-norm hidden states [B, L, H], new state)"""
    b, n, _ = x.shape
    dev = x.device
    state = state if state is not None else BackboneState()
    freqs = lm.compute_freqs_cis(pos.to(dev), dev)
    if causal or n <= 8:   # a short block still carries a mask: GatedAttention takes a maskless step of <= 8 rows as decode
        mask = causal_mask(n, state.length, x.dtype, dev) if causal else torch.zeros(n, state.length + n, dtype=x.dtype, device=dev)
    else:
        mask = None
    attention = optimized_attention_for_device(dev, mask=mask is not None, small_input=True)
    new = BackboneState(dict(state.attn), dict(state.conv), dict(state.rec), state.length + n)
    queue = comfy.model_prefetch.make_prefetch_queue(list(lm.layers), dev, {"prefetch_dynamic_vbars": True})
    for i, layer in enumerate(lm.layers):
        def core(i=i, layer=layer):
            nonlocal x
            h_in = layer.input_layernorm(x)
            if layer.layer_type == "linear_attention":
                h, new.conv[i], new.rec[i] = deltanet_step(layer.linear_attn, h_in, state.conv.get(i), state.rec.get(i))
            else:
                cache = _AttnCache(*state.attn.get(i, (None, None)))
                h, _ = layer.self_attn(h_in, attention_mask=mask, freqs_cis=freqs, optimized_attention=attention,
                                       past_key_value=cache)
                new.attn[i] = (cache.key, cache.value)
            x = x + h
            x = x + layer.mlp(x, norm=layer.post_attention_layernorm)
        comfy.model_prefetch.prefetch_queue_pop(queue, dev, layer, x.dtype, core=core, malloc_scope="block")
    comfy.model_prefetch.prefetch_queue_pop(queue, dev, None, malloc_scope="block")
    return lm.norm(x), new
