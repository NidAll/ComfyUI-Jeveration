"""From codes to pixels: the TA-TiTok 512-px decoders (checkpoint prefixes `decoder.` and `source_decoder.`) and the
CLIP ViT-L/14-336 text tower they read (`clip_text.`, ComfyUI's native CLIP text model).

The decoder is a 24-layer ViT over [cls + 32x32 patch queries + 128 code tokens + 77 text tokens] that writes pixels
directly (1x1 conv to 16*16*3 per patch, pixel shuffle, 3x3 conv). The source decoder adds a strided conv stem over
the source image, a task embedding, and a sigmoid-gated injection into the patch tokens after every 4th layer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.clip_model
import comfy.model_management
import comfy.ldm.modules.attention as attention

from . import config as C


def cast(p, dtype, device):
    return comfy.model_management.cast_to(p, dtype=dtype, device=device)


class _Attn(nn.Module):
    """nn.MultiheadAttention's parameters (`in_proj`, `out_proj`) on ComfyUI ops, batch-first"""

    def __init__(self, width, heads, ops, dtype, device):
        super().__init__()
        self.heads = heads
        self.in_proj = ops.Linear(width, 3 * width, dtype=dtype, device=device)
        self.out_proj = ops.Linear(width, width, dtype=dtype, device=device)

    def forward(self, x):
        return self.out_proj(attention.optimized_attention(*self.in_proj(x).chunk(3, dim=-1), self.heads))


class _Block(nn.Module):
    def __init__(self, width, heads, ops, dtype, device):
        super().__init__()
        self.ln_1 = ops.LayerNorm(width, dtype=dtype, device=device)
        self.attn = _Attn(width, heads, ops, dtype, device)
        self.ln_2 = ops.LayerNorm(width, dtype=dtype, device=device)
        self.mlp = nn.ModuleDict({"c_fc": ops.Linear(width, 4 * width, dtype=dtype, device=device),
                                  "c_proj": ops.Linear(4 * width, width, dtype=dtype, device=device)})

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp["c_proj"](F.gelu(self.mlp["c_fc"](self.ln_2(x))))


class _FFN(nn.Module):
    def __init__(self, width, patch, ops, dtype, device):
        super().__init__()
        self.conv = ops.Conv2d(width, patch * patch * 3, 1, dtype=dtype, device=device)


class DecoderTrunk(nn.Module):
    """TA-TiTok "large" text-aware decoder at 512 px"""

    def __init__(self, ops, dtype, device, width=C.DECODER_WIDTH, layers=C.DECODER_LAYERS, heads=C.DECODER_HEADS,
                 patch=C.DECODER_PATCH, n_codes=C.NUM_CODES, code_dim=C.CODE_DIM, size=C.IMAGE_SIZE):
        super().__init__()
        self.width, self.patch, self.grid = width, patch, size // patch
        p = lambda *s: nn.Parameter(torch.empty(*s, dtype=dtype, device=device), requires_grad=False)   # noqa: E731
        self.decoder_embed = ops.Linear(code_dim, width, dtype=dtype, device=device)
        self.class_embedding = p(1, width)
        self.positional_embedding = p(self.grid ** 2 + 1, width)
        self.mask_token = p(1, 1, width)
        self.latent_token_positional_embedding = p(n_codes, width)
        self.text_guidance_proj = ops.Linear(768, width, dtype=dtype, device=device)
        self.text_guidance_positional_embedding = p(C.CLIP_CONTEXT, width)
        self.ln_pre = ops.LayerNorm(width, dtype=dtype, device=device)
        self.transformer = nn.ModuleList([_Block(width, heads, ops, dtype, device) for _ in range(layers)])
        self.ln_post = ops.LayerNorm(width, dtype=dtype, device=device)
        self.ffn = _FFN(width, patch, ops, dtype, device)
        self.conv_out = ops.Conv2d(3, 3, 3, padding=1, dtype=dtype, device=device)

    def tokens(self, z, text, dtype):
        """code vectors z [B, N, code_dim] fp32 + CLIP text [B, 77, 768] -> the transformer input [B, 1 + g^2 + N + 77, W]"""
        b, dev = z.shape[0], z.device
        g2 = self.grid ** 2
        x = self.decoder_embed(z.to(dtype))
        x = x + cast(self.latent_token_positional_embedding, dtype, dev)[:x.shape[1]]
        q = torch.cat([cast(self.class_embedding, dtype, dev).view(1, 1, -1).expand(b, 1, -1),
                       cast(self.mask_token, dtype, dev).expand(b, g2, -1)], 1)
        q = q + cast(self.positional_embedding, dtype, dev)
        tg = self.text_guidance_proj(text.to(dtype)) + cast(self.text_guidance_positional_embedding, dtype, dev)
        return self.ln_pre(torch.cat([q, x, tg], 1))

    def pixels(self, x):
        """transformer output [B, L, W] -> image [B, 3, 512, 512] (not clamped)"""
        b, g = x.shape[0], self.grid
        x = self.ln_post(x[:, 1:1 + g * g])
        x = x.transpose(1, 2).reshape(b, self.width, g, g)
        y = self.ffn.conv(x.contiguous())
        p = self.patch                                                  # 'b (p1 p2 c) h w -> b c (h p1) (w p2)'
        y = y.view(b, p, p, 3, g, g).permute(0, 3, 4, 1, 5, 2).reshape(b, 3, g * p, g * p)
        return self.conv_out(y)

    def forward(self, z, text, dtype):
        x = self.tokens(z, text, dtype)
        for blk in self.transformer:
            x = blk(x)
        return self.pixels(x)


class _Gate(nn.Module):
    def __init__(self, width, ops, dtype, device):
        super().__init__()
        self.gx = ops.Linear(width, 1, dtype=dtype, device=device)
        self.gc = ops.Linear(width, 1, dtype=dtype, device=device)
        self.proj = ops.Linear(width, width, dtype=dtype, device=device)


class SourceDecoder(nn.Module):
    """the source decoder's own modules; its trunk is either its own or (shared_trunk) the plain decoder's"""

    def __init__(self, ops, dtype, device, shared_trunk, n_tasks=4, width=C.DECODER_WIDTH, layers=C.DECODER_LAYERS,
                 every=C.DECODER_GATE_EVERY):
        super().__init__()
        self.every = every
        if not shared_trunk:
            self.trunk = DecoderTrunk(ops, dtype, device)
        conv = lambda i, o, k, s, pad: ops.Conv2d(i, o, k, s, pad, dtype=dtype, device=device)   # noqa: E731
        self.cond_in = nn.Sequential(conv(3, 64, 3, 2, 1), nn.GELU(), conv(64, 128, 3, 2, 1), nn.GELU(),
                                     conv(128, 256, 3, 2, 1), nn.GELU(), conv(256, width, 2, 2, 0))
        self.cond_task = ops.Embedding(n_tasks + 1, width, dtype=dtype, device=device)
        self.cond_gates = nn.ModuleList([_Gate(width, ops, dtype, device) for _ in range(len(range(every - 1, layers, every)))])

    def _load_from_state_dict(self, sd, prefix, *args, **kwargs):
        # an unshared trunk is stored under the decoder's own names: source_decoder.transformer.* -> .trunk.transformer.*
        if hasattr(self, "trunk"):
            for k in [k for k in sd if k.startswith(prefix) and not k.startswith((prefix + "cond_", prefix + "trunk."))]:
                sd[prefix + "trunk." + k[len(prefix):]] = sd.pop(k)
        super()._load_from_state_dict(sd, prefix, *args, **kwargs)

    def forward(self, trunk, z, text, source, task, dtype):
        """source [B, 3, 512, 512] in [0, 1], task [B] ids (> 0) -> image [B, 3, 512, 512]"""
        trunk = getattr(self, "trunk", trunk)
        g2 = trunk.grid ** 2
        ce = self.cond_in(source.to(dtype).contiguous()).flatten(2).transpose(1, 2)      # [B, g^2, W]
        ce = ce + self.cond_task(task, out_dtype=dtype).unsqueeze(1).to(ce.dtype)
        x = trunk.tokens(z, text, dtype)
        k = 0
        for i, blk in enumerate(trunk.transformer):
            x_in = x
            x = blk(x)
            if (i + 1) % self.every == 0:
                m = self.cond_gates[k]
                k += 1
                sx = torch.sigmoid(m.gx(x_in[:, 1:1 + g2]))
                sc = torch.sigmoid(m.gc(ce))
                hq = x[:, 1:1 + g2] * (1 - sx) + sc * m.proj(ce)
                x = torch.cat([x[:, :1], hq.to(x.dtype), x[:, 1 + g2:]], 1)
        return trunk.pixels(x)


class Codec(nn.Module):
    """the codec root: CLIP text tower + plain decoder + source decoder (checkpoint prefixes kept as module names)"""

    def __init__(self, ops, dtype, device, shared_trunk):
        super().__init__()
        self.clip_text = comfy.clip_model.CLIPTextModel(C.CLIP_TEXT_CONFIG, dtype, device, ops)
        self.decoder = DecoderTrunk(ops, dtype, device)
        self.source_decoder = SourceDecoder(ops, dtype, device, shared_trunk)

    def text_guidance(self, ids, dtype):
        """open_clip token ids [B, 77] -> per-token CLIP text output after ln_final [B, 77, 768] fp32"""
        return self.clip_text.text_model(input_tokens=ids, dtype=dtype)[0].float()

    def decode(self, z, text, dtype, source=None, task=None):
        if source is None:
            return self.decoder(z, text, dtype).float()
        return self.source_decoder(self.decoder, z, text, source, task, dtype).float()
