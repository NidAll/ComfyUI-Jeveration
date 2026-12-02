#!/usr/bin/env python3
"""Inspect, reference and convert Jeveration into ComfyUI-native single-file checkpoints.

Subcommands
    inspect    list every tensor of the three released .pt files, check them against the architecture, test whether the
               plain and source decoders share their transformer trunk, optionally verify sha256 -> inventory.json
    reference  fp32 gold outputs of the upstream pipeline (text-to-image, image-to-image, dense) with the random states
               recorded, layers split across devices -> reference.safetensors + reference.json + PNGs
    build      stream one checkpoint (schema "comfy-jeveration-v1", see AGENTS.md) tensor by tensor; LoRA merged in fp32
               -> jeveration_<variant>.safetensors. Variants: bf16, int8_convrot, w4a8_convrot (ComfyUI-native
               `comfy_quant` layers, quantized from the fp32-merged weights)

Inputs (local folders, nothing is downloaded here):
    --jeveration-dir   jeveration.pt, decoder512.pt, source_decoder512.pt, config.json  (linlinlinlinsdada/Jeveration)
    --qwen-dir         Qwen/Qwen3.5-4B @ 851bf6e: *.safetensors, config.json, tokenizer files
    --tatitok-dir      turkeyju/tokenizer_tatitok_bl128_vq @ 7650d46: model.safetensors, config.json
    --clip-dir         timm/vit_large_patch14_clip_336.openai @ 81e38ef: open_clip_model.safetensors
    --code-dir         a checkout of github.com/Carol-lyh/Jeveration @ cf74be3 (reference only)
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import torch

FORMAT = "comfy-jeveration-v1"
PINS = {
    "jeveration_weights": ("linlinlinlinsdada/Jeveration", "48c66dceebe76fbfa588072547d5360f8029ee29"),
    "jeveration_code": ("Carol-lyh/Jeveration", "cf74be36efe522bdf49adc3326fe233190731812"),
    "backbone": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "tatitok": ("turkeyju/tokenizer_tatitok_bl128_vq", "7650d466a955c754265d20e57513518a4e049f00"),
    "clip_text": ("timm/vit_large_patch14_clip_336.openai", "81e38efc4637de5023b10e75a7f9bd1c6fa6b010"),
}
# sha256 of the released files (Hugging Face LFS oids)
SHA256 = {
    "jeveration.pt": "93ed4b40ac245922bb59159e8643f5444f8b028473e671227ded848eba27b694",
    "decoder512.pt": "362f6d6f27febacf55cfa28d4d09e0d0fe481117c2f120dc274ddc0a6f3d11d4",
    "source_decoder512.pt": "881c0919dfbb2a454d601ef7b2b253b13e97a50d0aa1e6209aa34d76bd76ffb3",
}

# ---- fixed settings of the released checkpoint (upstream jeveration/config.py @ cf74be3) ------------------------------------
LORA_RANK = 256
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj",
                "down_proj")
JEV_CONFIG = {
    "num_codes": 128, "code_dim": 64, "codebook_size": 8192, "mask_prob": 0.6, "state_noise": 0.1, "image_size": 512,
    "lora_rank": LORA_RANK, "lora_alpha": LORA_RANK, "lora_targets": list(LORA_TARGETS),
    "head_width": 2048, "head_depth": 8, "head_heads": 16, "cond_dim": 512, "time_dim": 256,
    "max_prompt_tokens": 128, "t2i_template": "Generate an image: {prompt}",
    "i2i_instructions": {
        "hed": ["Generate an image that follows this soft edge map. {cap}",
                "Render a picture with the structure of these soft edges. {cap}",
                "Create an image whose contours match this HED edge map. {cap}"],
        "depth": ["Generate an image with this depth map. {cap}",
                  "Render a picture whose depth layout matches this depth map. {cap}",
                  "Create an image that follows this depth map (bright is near). {cap}"],
        "colorize": ["Colorize this black-and-white photo.",
                     "Add natural colors to this grayscale image.",
                     "Turn this grayscale picture into a color image."],
    },
    "style_prefix": "Edit the image: ",
    "style_instructions": {
        "anime": "Convert this image into a clean modern anime illustration, keep the same composition.",
        "ghibli": "Transform this photo into a Studio Ghibli style anime illustration, keep the same composition and subjects.",
        "watercolor": "Repaint this entire image as a loose watercolor painting on paper: soft washes, bleeding edges, visible "
                      "paper texture, light pencil lines. Keep the same composition, people and objects in the same places.",
    },
    "decoder_task_id": {"hed": 1, "depth": 2, "colorize": 3, "anime": 4, "ghibli": 4, "watercolor": 4},
    "dense_input_hw": [576, 768], "dense_cell": 32, "dense_sub": 8, "dense_head_width": 1024,
    "nyu13": ["bed", "books", "ceiling", "chair", "floor", "furniture", "objects", "picture", "sofa", "table", "tv", "wall",
              "window"],
    "dense_channels": {"seg": 13, "depth": 1, "normal": 3},
}
JEV_CONFIG["dense_instructions"] = {
    "seg": "Segment the image: give every pixel one of these classes: " + ", ".join(JEV_CONFIG["nyu13"]) + ".",
    "depth": "Estimate the depth of every pixel of the image, in meters.",
    "normal": "Estimate the surface normal of every pixel of the image.",
}

# Non-LM Jeveration parameters kept in fp32 (they produce the code logits or are tiny); everything else bf16.
FP32_JEV_PREFIXES = ("code_head.", "code_wide.", "z_in.", "z_pos", "mask_emb", "dense_")
VARIANTS = ("bf16", "int8_convrot", "w4a8_convrot")
# w4a8_convrot: these language-model layers keep int8 for their MLP and DeltaNet projections (first and last two)
W4A8_INT8_LAYERS = (0, 1, 30, 31)
# component groups that can be kept in bf16 with --keep-bf16
QUANT_GROUPS = ("embed", "lm", "vision", "head", "decoder", "clip_text")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================================================================
# Streaming safetensors writer: header first (all shapes are known), then one tensor at a time
# =============================================================================================================================
_ST_DTYPE = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.uint8: "U8", torch.int8: "I8",
             torch.int32: "I32", torch.int64: "I64", torch.float8_e4m3fn: "F8_E4M3"}


class Entry:
    """one output tensor: its name, dtype and shape up front, and a function that makes it"""

    __slots__ = ("name", "dtype", "shape", "produce", "src")

    def __init__(self, name, dtype, shape, produce, src=None):
        """src: the tensor at source precision (fp32 for merged LoRA weights), read by the quantized variants"""
        self.name, self.dtype, self.shape, self.produce = name, dtype, tuple(int(s) for s in shape), produce
        self.src = src or produce

    @property
    def nbytes(self):
        return math.prod(self.shape) * torch.empty((), dtype=self.dtype).element_size()


def safetensors_header(entries, metadata):
    header, off = {}, 0
    for e in entries:
        header[e.name] = {"dtype": _ST_DTYPE[e.dtype], "shape": list(e.shape), "data_offsets": [off, off + e.nbytes]}
        off += e.nbytes
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    return raw, off


def write_safetensors_streaming(path, entries, metadata=None, progress=True):
    """Write `entries` to `path` (atomically, via a .partial file). Each produce() result is checked against the declared
    dtype and shape, written, and dropped before the next one is made. -> total bytes"""
    names = [e.name for e in entries]
    assert len(set(names)) == len(names), "duplicate tensor names"
    raw, data_bytes = safetensors_header(entries, metadata)
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    done, t0 = 0, time.time()
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for i, e in enumerate(entries):
            t = e.produce()
            if t.dtype != e.dtype or tuple(t.shape) != e.shape:
                raise ValueError(f"{e.name}: made {t.dtype} {tuple(t.shape)}, declared {e.dtype} {e.shape}")
            t = t.detach().to("cpu").contiguous()
            if t.numel():
                f.write(t.reshape(-1).view(torch.uint8).numpy().data)
            done += e.nbytes
            del t
            if progress and (i % 50 == 0 or i == len(entries) - 1):
                rate = done / max(time.time() - t0, 1e-6) / 1e6
                log(f"  {i + 1}/{len(entries)} tensors, {done / 1e9:.2f}/{data_bytes / 1e9:.2f} GB ({rate:.0f} MB/s)")
    os.replace(tmp, path)
    return 8 + len(raw) + data_bytes


# =============================================================================================================================
# ComfyUI-native quantized layers (comfy_quant): int8 per-channel ConvRot and asymmetric W4A8 ConvRot
# comfy_kitchen when present; otherwise a bit-exact pure-PyTorch codec of the same layouts
# =============================================================================================================================
LUT16 = (-0.980602, -0.794529, -0.638165, -0.500986, -0.377321, -0.263187, -0.155210, -0.050720,
         0.052541, 0.156985, 0.265284, 0.379533, 0.502636, 0.638953, 0.794876, 0.980671)   # comfy_kitchen _FIXED_LUT
CONVROT = 256
W4_GROUP = 16


def quant_conf(kind, weight_only=False):
    """the comfy_quant JSON of a layer. weight_only: ComfyUI dequantizes the weight and multiplies in the compute dtype
    (`full_precision_matrix_mult`), so activations are never quantized; the weights stay int8/int4 in file and VRAM."""
    conf = ({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT} if kind == "int8" else
            {"format": "asym_w4a8_int8", "group_size": W4_GROUP, "convrot": True, "convrot_groupsize": CONVROT})
    if weight_only:
        conf["full_precision_matrix_mult"] = True
    return conf


def json_u8(payload):
    raw = json.dumps(payload).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def hadamard(size, device):
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32, device=device)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    assert h.shape[0] == size, f"ConvRot group {size} is not a power of 4"
    return h / size ** 0.5


def rotate(w, group=CONVROT):
    n, k = w.shape
    return (w.view(n, k // group, group) @ hadamard(group, w.device).t()).reshape(n, k)


def _ck_layouts():
    try:
        import comfy_kitchen as ck
        from comfy_kitchen.tensor import AsymW4A8Int8Layout, TensorWiseINT8Layout
        return ck, TensorWiseINT8Layout, AsymW4A8Int8Layout
    except ImportError:
        return None, None, None


def _ck_context(ck, device):
    import contextlib
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 0):
        return ck.use_backend("eager")
    return contextlib.nullcontext()


def quant_int8(w, codec="auto"):
    """fp32 [N, K] -> int8 per-output-channel (per-row for an embedding table), ConvRot 256 over K"""
    ck, int8_layout, _ = _ck_layouts()
    if ck is not None and codec != "pure":
        with _ck_context(ck, w.device):
            q, params = int8_layout.quantize(w, per_channel=True, convrot=True, convrot_groupsize=CONVROT)
        scale = params.scale
    else:
        qs, ss = [], []
        for r in range(0, w.shape[0], 4096):
            sub = rotate(w[r:r + 4096])
            sc = (sub.abs().amax(1, keepdim=True) / 127.0).clamp(min=1e-8)
            qs.append((sub / sc).round_().clamp_(-127, 127).to(torch.int8))
            ss.append(sc)
        q, scale = torch.cat(qs), torch.cat(ss)
    return {"weight": q.to(torch.int8), "weight_scale": scale.float().reshape(w.shape[0], 1),
            "comfy_quant": json_u8(quant_conf("int8"))}


def quant_w4a8(w, codec="auto"):
    """fp32 [N, K] -> packed int4 codes on the Lloyd-Max codebook, fp8 group-16 scales, fp32 channel scales, ConvRot 256"""
    n, k = w.shape
    ck, _, w4_layout = _ck_layouts()
    if ck is not None and codec != "pure":
        with _ck_context(ck, w.device):
            q, params = w4_layout.quantize(w, group_size=W4_GROUP, convrot_groupsize=CONVROT, symmetric=True,
                                           scale_dtype=torch.float8_e4m3fn, codebook=True, bits=4, scale_search=False)
        s_rel, s_ch, cb = params.scale, params.s_channel, params.codebook
    else:
        lut = torch.tensor(LUT16, dtype=torch.float32, device=w.device)
        qs, rs, cs = [], [], []

        def nearest(x):
            pos = torch.searchsorted(lut, x.contiguous())
            lo, hi = (pos - 1).clamp(0, 15), pos.clamp(0, 15)
            return torch.where((x - lut[hi]).abs() < (x - lut[lo]).abs(), hi, lo)
        for r in range(0, n, 1024):
            sub = rotate(w[r:r + 1024])
            gw = sub.view(sub.shape[0], k // W4_GROUP, W4_GROUP)
            gs = gw.abs().amax(-1, keepdim=True).clamp(min=1e-8)
            idx = nearest(gw / gs)
            for _ in range(2):                                    # 2 ALS refinements of the group scale
                ql = lut[idx]
                gs = ((gw * ql).sum(-1, keepdim=True) / (ql * ql).sum(-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-8)
                idx = nearest(gw / gs)
            sch = ((lut[idx] * gs).abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8)
            srel = (gs.squeeze(-1) / sch.unsqueeze(1)).to(torch.float8_e4m3fn)
            lv = (lut.view(1, 1, -1) * srel.float().unsqueeze(-1)).round_().clamp_(-127, 127)
            tg = (gw / sch.view(-1, 1, 1)).reshape(-1, W4_GROUP).contiguous()
            lvf = lv.reshape(-1, 16).contiguous()
            pos = torch.searchsorted(lvf, tg)
            lo, hi = (pos - 1).clamp(0, 15), pos.clamp(0, 15)
            code = torch.where((tg - lvf.gather(1, hi)).abs() < (tg - lvf.gather(1, lo)).abs(), hi, lo).view(-1, k)
            qs.append(((code[:, 0::2] & 15) | ((code[:, 1::2] & 15) << 4)).to(torch.int8))
            rs.append(srel)
            cs.append(sch)
        q, s_rel, s_ch, cb = torch.cat(qs), torch.cat(rs), torch.cat(cs), lut
    return {"weight": q.to(torch.int8).reshape(n, k // 2), "weight_s_rel": s_rel.to(torch.float8_e4m3fn).reshape(n, k // W4_GROUP),
            "weight_s_channel": s_ch.float().reshape(n), "weight_codebook": cb.float().reshape(16),
            "comfy_quant": json_u8(quant_conf("w4a8"))}


QUANT_FIELDS = {
    "int8": lambda n, k: {"weight": (torch.int8, (n, k)), "weight_scale": (torch.float32, (n, 1)),
                          "comfy_quant": (torch.uint8, None)},
    "w4a8": lambda n, k: {"weight": (torch.int8, (n, k // 2)), "weight_s_rel": (torch.float8_e4m3fn, (n, k // W4_GROUP)),
                          "weight_s_channel": (torch.float32, (n,)), "weight_codebook": (torch.float32, (16,)),
                          "comfy_quant": (torch.uint8, None)},
}
_LM_W4A8 = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
            "linear_attn.out_proj")
_LM_LINEARS = _LM_W4A8 + ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
_VISION_LINEARS = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
_HEAD_LINEARS = ("qkv", "proj", "mlp.0", "mlp.2")
_DECODER_LINEARS = ("attn.in_proj", "attn.out_proj", "mlp.c_fc", "mlp.c_proj")
_CLIP_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2")


def quant_kind(name, variant, keep=(), int8_layers=W4A8_INT8_LAYERS):
    """-> (group, "int8" | "w4a8") for a weight that the variant quantizes, else None. Norms, convs, biases, positional
    and adaLN tensors, the small DeltaNet a/b projections and every fp32 head stay at their stored precision."""
    if variant == "bf16" or not name.endswith(".weight"):
        return None
    mod = name[:-len(".weight")]
    parts = mod.split(".")
    if mod == "lm.model.embed_tokens":
        group, kind = "embed", "int8"
    elif mod.startswith("lm.model.layers.") and mod.split(".", 4)[4] in _LM_LINEARS:
        group, sub, layer = "lm", mod.split(".", 4)[4], int(parts[3])
        kind = "w4a8" if variant == "w4a8_convrot" and sub in _LM_W4A8 and layer not in int8_layers else "int8"
    elif (mod.startswith("lm.visual.blocks.") and mod.split(".", 4)[4] in _VISION_LINEARS) or \
            mod in ("lm.visual.merger.linear_fc1", "lm.visual.merger.linear_fc2"):
        group, kind = "vision", "int8"
    elif mod.startswith("jev.head.blocks.") and mod.split(".", 4)[4] in _HEAD_LINEARS:
        group, kind = "head", "int8"
    elif mod.startswith(("decoder.transformer.", "source_decoder.transformer.")) and \
            mod.split(".", 3)[3] in _DECODER_LINEARS:
        group, kind = "decoder", "int8"
    elif mod.startswith("clip_text.text_model.encoder.layers.") and mod.split(".", 5)[5] in _CLIP_LINEARS:
        group, kind = "clip_text", "int8"
    else:
        return None
    return None if group in keep else (group, kind)


def dequant_rotated(fields, kind):
    """comfy_quant fields -> the weight in the ConvRot (rotated) domain, fp32; ConvRot is orthonormal, so errors measured
    here equal errors on the original weight"""
    q = fields["weight"]
    if kind == "int8":
        return q.float() * fields["weight_scale"].float()
    n, k2 = q.shape
    u = q.view(torch.uint8)
    code = torch.stack([u & 15, u >> 4], -1).reshape(n, 2 * k2).long()
    lv = (fields["weight_codebook"].float().view(1, 1, -1) * fields["weight_s_rel"].float().unsqueeze(-1)).round().clamp(-127, 127)
    vals = lv.gather(2, code.view(n, -1, W4_GROUP))
    return vals.reshape(n, -1) * fields["weight_s_channel"].float().view(n, 1)


class _QuantGroup:
    """quantizes one weight on first request and hands out its fields; recomputes when asked again (verify). The
    relative error of the first quantization goes to `errors[name]`."""

    def __init__(self, src, kind, device, codec, name=None, errors=None, weight_only=False):
        self.src, self.kind, self.device, self.codec, self.out = src, kind, device, codec, None
        self.name, self.errors, self.weight_only = name, errors, weight_only

    def get(self, field):
        if self.out is None:
            w = self.src().to(self.device, torch.float32)
            self.out = (quant_int8 if self.kind == "int8" else quant_w4a8)(w, self.codec)
            self.out["comfy_quant"] = json_u8(quant_conf(self.kind, self.weight_only))
            if self.errors is not None and self.name not in self.errors:
                ref = rotate(w)
                self.errors[self.name] = ((dequant_rotated(self.out, self.kind) - ref).norm() / ref.norm().clamp(min=1e-12)).item()
            del w
        t = self.out.pop(field)
        if not self.out:
            self.out = None
        return t.cpu()


def quantize_entries(entries, variant, device, keep=(), codec="auto", int8_layers=W4A8_INT8_LAYERS, errors=None,
                     weight_only=()):
    """replace every weight the variant quantizes by its comfy_quant fields -> (entries, {group/kind: count}); `errors`
    (a dict) collects each weight's relative quantization error as the file is written; layers of the `weight_only`
    groups multiply in the compute dtype (no activation quantization)"""
    out, counts = [], {}
    for e in entries:
        qk = quant_kind(e.name, variant, keep, int8_layers)
        if qk is None:
            out.append(e)
            continue
        group, kind = qk
        assert len(e.shape) == 2 and e.shape[1] % CONVROT == 0, f"{e.name}: {e.shape} cannot take ConvRot {CONVROT}"
        counts[f"{group}/{kind}"] = counts.get(f"{group}/{kind}", 0) + 1
        wo = group in weight_only
        if wo:
            counts[f"{group}/{kind}/weight_only"] = counts.get(f"{group}/{kind}/weight_only", 0) + 1
        g = _QuantGroup(e.src, kind, device, codec, e.name, errors, wo)
        base = e.name[:-len("weight")]
        for field, (dt, shape) in QUANT_FIELDS[kind](*e.shape).items():
            if shape is None:                                     # comfy_quant: the JSON's length is known up front
                payload = quant_conf(kind, wo)
                shape = (len(json.dumps(payload).encode("utf-8")),)
            out.append(Entry(base + field, dt, shape, lambda g=g, f=field: g.get(f)))
    return out, counts


# =============================================================================================================================
# Sources
# =============================================================================================================================
def load_pt(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def decoder_state(path):
    sd = load_pt(path)
    return sd.get("ema_plain", sd)


class QwenShards:
    """lazy access to the tensors of a folder of safetensors shards"""

    def __init__(self, folder):
        from safetensors import safe_open
        self.files, self.where = {}, {}
        for f in sorted(Path(folder).glob("*.safetensors")):
            h = safe_open(str(f), "pt")
            self.files[str(f)] = h
            for k in h.keys():
                self.where[k] = str(f)
        if not self.where:
            raise FileNotFoundError(f"no *.safetensors in {folder}")

    def keys(self):
        return list(self.where)

    def shape(self, k):
        return tuple(self.files[self.where[k]].get_slice(k).get_shape())

    def get(self, k):
        return self.files[self.where[k]].get_tensor(k)


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# =============================================================================================================================
# Architecture expectations
# =============================================================================================================================
def qwen_text_config(qwen_dir):
    cfg = json.loads((Path(qwen_dir) / "config.json").read_text())
    return cfg.get("text_config", cfg), cfg.get("vision_config", {})


def lora_shapes(tc):
    """{module path under the language model: (out_features, in_features)} of every LoRA-wrapped linear"""
    h, inter = tc["hidden_size"], tc["intermediate_size"]
    hd, nh, nkv = tc["head_dim"], tc["num_attention_heads"], tc["num_key_value_heads"]
    kd = tc["linear_num_key_heads"] * tc["linear_key_head_dim"]
    vd = tc["linear_num_value_heads"] * tc["linear_value_head_dim"]
    gate = 2 if tc.get("attn_output_gate", True) else 1
    out = {}
    for i, lt in enumerate(tc["layer_types"]):
        p = f"layers.{i}"
        if lt == "full_attention":
            out.update({f"{p}.self_attn.q_proj": (nh * hd * gate, h), f"{p}.self_attn.k_proj": (nkv * hd, h),
                        f"{p}.self_attn.v_proj": (nkv * hd, h), f"{p}.self_attn.o_proj": (h, nh * hd)})
        else:
            out.update({f"{p}.linear_attn.in_proj_qkv": (2 * kd + vd, h), f"{p}.linear_attn.in_proj_z": (vd, h),
                        f"{p}.linear_attn.out_proj": (h, vd)})
        out.update({f"{p}.mlp.gate_proj": (inter, h), f"{p}.mlp.up_proj": (inter, h), f"{p}.mlp.down_proj": (h, inter)})
    return out


def check_lora(ema, tc, rank=None):
    """assert the checkpoint's LoRA keys are exactly the expected modules and shapes -> number of LoRA parameters"""
    rank = LORA_RANK if rank is None else rank
    want = lora_shapes(tc)
    got = {k[len("lm."):-len(".lora_A")] for k in ema if k.startswith("lm.") and k.endswith(".lora_A")}
    missing, extra = sorted(set(want) - got), sorted(got - set(want))
    assert not missing and not extra, f"LoRA modules: missing {missing[:3]}, unexpected {extra[:3]}"
    other_lm = [k for k in ema if k.startswith("lm.") and not k.endswith((".lora_A", ".lora_B"))]
    assert not other_lm, f"unexpected language-model tensors in the checkpoint: {other_lm[:3]}"
    n = 0
    for m, (o, i) in want.items():
        a, b = ema[f"lm.{m}.lora_A"], ema[f"lm.{m}.lora_B"]
        assert tuple(a.shape) == (rank, i) and tuple(b.shape) == (o, rank), f"{m}: A {tuple(a.shape)} B {tuple(b.shape)}"
        n += a.numel() + b.numel()
    return n


# =============================================================================================================================
# inspect
# =============================================================================================================================
def describe(sd):
    return {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in sd.items()}


def trunk_identical(plain, source):
    """True when every non-`cond_` tensor of the source decoder equals the plain decoder's, with the same key set"""
    ps = {k for k in plain}
    ss = {k for k in source if not k.startswith("cond_")}
    if ps != ss:
        return False
    return all(plain[k].shape == source[k].shape and torch.equal(plain[k], source[k]) for k in ps)


def cmd_inspect(args):
    jd = Path(args.jeveration_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"pins": PINS}
    if args.verify_sha:
        report["sha256"] = {}
        for name, want in SHA256.items():
            got = sha256_file(jd / name)
            report["sha256"][name] = {"ok": got == want, "got": got}
            log(f"sha256 {name}: {'ok' if got == want else 'MISMATCH ' + got}")
            assert got == want, f"{name}: sha256 mismatch"
    ck = load_pt(jd / "jeveration.pt")
    report["jeveration_top_keys"] = sorted(ck)
    ema = ck["ema"]
    tc, vc = qwen_text_config(args.qwen_dir) if args.qwen_dir else (None, None)
    n_lora = check_lora(ema, tc) if tc else sum(v.numel() for k, v in ema.items() if k.startswith("lm."))
    groups = {}
    for k, v in ema.items():
        g = "lora" if k.startswith("lm.") else k.split(".")[0]
        groups[g] = groups.get(g, 0) + v.numel()
    dtypes = sorted({str(v.dtype) for v in ema.values()})
    report["jeveration"] = {"n_tensors": len(ema), "params_by_group": groups, "params_total": sum(groups.values()),
                            "lora_params": n_lora, "dtypes": dtypes, "lat_mean": list(ck["lat_mean"].shape),
                            "lat_std": list(ck["lat_std"].shape), "tensors": describe(ema)}
    log(f"jeveration.pt: {len(ema)} tensors, {sum(groups.values()) / 1e6:.1f} M params, dtypes {dtypes}, "
        f"LoRA {n_lora / 1e6:.1f} M" + (" (modules and shapes as expected)" if tc else ""))
    for g, n in sorted(groups.items(), key=lambda x: -x[1]):
        log(f"  {g:16s} {n / 1e6:9.2f} M")
    plain, source = decoder_state(jd / "decoder512.pt"), decoder_state(jd / "source_decoder512.pt")
    shared = trunk_identical(plain, source)
    report["decoder"] = {"n_tensors": len(plain), "params": sum(v.numel() for v in plain.values()), "tensors": describe(plain)}
    report["source_decoder"] = {"n_tensors": len(source), "params": sum(v.numel() for v in source.values()),
                                "cond_keys": sorted(k for k in source if k.startswith("cond_")), "tensors": describe(source)}
    report["source_decoder_shares_trunk"] = shared
    log(f"decoder512: {len(plain)} tensors, {report['decoder']['params'] / 1e6:.1f} M; source: {len(source)} tensors, "
        f"{report['source_decoder']['params'] / 1e6:.1f} M; trunk shared: {shared}")
    if args.qwen_dir:
        q = QwenShards(args.qwen_dir)
        prefixes = {}
        for k in q.keys():
            p = ".".join(k.split(".")[:2])
            prefixes[p] = prefixes.get(p, 0) + 1
        report["qwen_key_prefixes"] = prefixes
        log(f"Qwen3.5 shards: {len(q.keys())} tensors, prefixes {prefixes}")
    if args.clip_dir:
        from safetensors import safe_open
        with safe_open(str(Path(args.clip_dir) / "open_clip_model.safetensors"), "pt") as f:
            report["clip_text_keys"] = sorted(k for k in f.keys() if not k.startswith("visual."))
    (out / "inventory.json").write_text(json.dumps(report, indent=1))
    log(f"wrote {out / 'inventory.json'}")
    return report


# =============================================================================================================================
# build
# =============================================================================================================================
def jev_dtype(name):
    return torch.float32 if name.startswith(FP32_JEV_PREFIXES) else torch.bfloat16


def open_clip_text_to_hf(keys_shapes):
    """open_clip text keys -> [(hf name, open_clip key, row slice or None)] for the CLIP text tower"""
    plan = []
    for k, shape in keys_shapes.items():
        if k.startswith("visual.") or k in ("text_projection", "logit_scale", "attn_mask"):
            continue
        if k == "token_embedding.weight":
            plan.append(("text_model.embeddings.token_embedding.weight", k, None))
        elif k == "positional_embedding":
            plan.append(("text_model.embeddings.position_embedding.weight", k, None))
        elif k.startswith("ln_final."):
            plan.append(("text_model.final_layer_norm." + k.split(".")[-1], k, None))
        elif k.startswith("transformer.resblocks."):
            i, rest = k[len("transformer.resblocks."):].split(".", 1)
            p = f"text_model.encoder.layers.{i}."
            if rest in ("attn.in_proj_weight", "attn.in_proj_bias"):
                d = shape[0] // 3
                suffix = "weight" if rest.endswith("weight") else "bias"
                for j, n in enumerate(("q_proj", "k_proj", "v_proj")):
                    plan.append((p + f"self_attn.{n}.{suffix}", k, (j * d, (j + 1) * d)))
            else:
                m = {"attn.out_proj.weight": "self_attn.out_proj.weight", "attn.out_proj.bias": "self_attn.out_proj.bias",
                     "ln_1.weight": "layer_norm1.weight", "ln_1.bias": "layer_norm1.bias",
                     "ln_2.weight": "layer_norm2.weight", "ln_2.bias": "layer_norm2.bias",
                     "mlp.c_fc.weight": "mlp.fc1.weight", "mlp.c_fc.bias": "mlp.fc1.bias",
                     "mlp.c_proj.weight": "mlp.fc2.weight", "mlp.c_proj.bias": "mlp.fc2.bias"}
                if rest not in m:
                    raise KeyError(f"unknown open_clip text key {k}")
                plan.append((p + m[rest], k, None))
        else:
            raise KeyError(f"unknown open_clip key {k}")
    return plan


def decoder_name(k):
    k = k.replace(".attn.in_proj_weight", ".attn.in_proj.weight").replace(".attn.in_proj_bias", ".attn.in_proj.bias")
    return "ffn.conv." + k[len("ffn.0."):] if k.startswith("ffn.0.") else k


def compute_prompt_ids(qwen_dir):
    """the chat-template pieces around prompts and images, as upstream prompts.py builds them (thinking disabled)"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(qwen_dir))
    marker = "\u0000PROMPT\u0000"
    text = tok.apply_chat_template([{"role": "user", "content": JEV_CONFIG["t2i_template"].format(prompt=marker)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    head, tail = text.split(marker)
    src = tok.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": marker}]}],
                                  tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert src.count("<|image_pad|>") == 1 and src.count(marker) == 1, repr(src)
    s_head, rest = src.split("<|image_pad|>")
    s_mid, s_tail = rest.split(marker)
    ids = lambda s: [int(t) for t in tok(s, add_special_tokens=False)["input_ids"]]  # noqa: E731
    out = {"t2i_head": ids(head), "t2i_tail": ids(tail), "src_head": ids(s_head), "src_mid": ids(s_mid),
           "src_tail": ids(s_tail), "pad_id": int(tok.pad_token_id), "t2i_text": text, "src_text": src}
    assert out["src_mid"], "the template has no end-of-vision token after the image"
    return out


def plan_checkpoint(args, variant="bf16"):
    """-> (entries, metadata, stats) for one variant; nothing is materialised until the writer calls produce()"""
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r}; choose from {', '.join(VARIANTS)}")
    jd = Path(args.jeveration_dir)
    dev = torch.device(args.merge_device)
    tc, vc = qwen_text_config(args.qwen_dir)
    ck = load_pt(jd / "jeveration.pt")
    ema = ck["ema"]
    check_lora(ema, tc)
    q = QwenShards(args.qwen_dir)
    entries, stats = [], {"merged": 0, "dropped": []}

    # ---- language model + vision tower, LoRA merged in fp32 -------------------------------------------------------------
    lora_bases = {k[len("lm."):-len(".lora_A")] for k in ema if k.endswith(".lora_A")}
    used = set()
    for k in sorted(q.keys()):
        if k.startswith("model.language_model."):
            rest = k[len("model.language_model."):]
            name = "lm.model." + rest
        elif k.startswith("model.visual."):
            name = "lm.visual." + k[len("model.visual."):]
            rest = None
        elif k.startswith(("mtp.", "lm_head.")):
            stats["dropped"].append(k)
            continue
        else:
            raise KeyError(f"unexpected Qwen3.5 tensor {k}")
        shape = q.shape(k)
        mod = rest[:-len(".weight")] if rest and rest.endswith(".weight") else None
        if mod in lora_bases:
            used.add(mod)

            def src(k=k, mod=mod):
                w = q.get(k).to(dev, torch.float32)
                a = ema[f"lm.{mod}.lora_A"].to(dev, torch.float32)
                b = ema[f"lm.{mod}.lora_B"].to(dev, torch.float32)
                return w.addmm_(b, a)                              # W + (alpha / r) B A, alpha == r
            stats["merged"] += 1
        else:
            def src(k=k):
                return q.get(k)
        entries.append(Entry(name, torch.bfloat16, shape, lambda src=src: src().to(torch.bfloat16), src))
    assert used == lora_bases, f"LoRA bases without a Qwen3.5 weight: {sorted(lora_bases - used)[:3]}"

    # ---- Jeveration heads, statistics and codebook ------------------------------------------------------------------------
    for k in sorted(ema):
        if k.startswith("lm."):
            continue
        dt = jev_dtype(k)
        entries.append(Entry("jev." + k, dt, ema[k].shape, lambda k=k, dt=dt: ema[k].to(dt), lambda k=k: ema[k]))
    for k in ("lat_mean", "lat_std"):
        entries.append(Entry("jev." + k, torch.float32, ck[k].shape, lambda k=k: ck[k].float()))
    from safetensors import safe_open
    tat = safe_open(str(Path(args.tatitok_dir) / "model.safetensors"), "pt")
    cb_shape = tuple(tat.get_slice("quantize.embedding.weight").get_shape())
    assert cb_shape == (JEV_CONFIG["codebook_size"], JEV_CONFIG["code_dim"]), cb_shape
    entries.append(Entry("jev.codebook", torch.float16, cb_shape,
                         lambda: tat.get_tensor("quantize.embedding.weight").float().half()))   # fp16, as in training

    # ---- decoders ----------------------------------------------------------------------------------------------------------
    plain, source = decoder_state(jd / "decoder512.pt"), decoder_state(jd / "source_decoder512.pt")
    shared = trunk_identical(plain, source)
    for k in sorted(plain):
        entries.append(Entry("decoder." + decoder_name(k), torch.bfloat16, plain[k].shape,
                             lambda k=k: plain[k].to(torch.bfloat16), lambda k=k: plain[k]))
    for k in sorted(source):
        if shared and not k.startswith("cond_"):
            continue
        entries.append(Entry("source_decoder." + decoder_name(k), torch.bfloat16, source[k].shape,
                             lambda k=k: source[k].to(torch.bfloat16), lambda k=k: source[k]))

    # ---- CLIP ViT-L/14-336 text tower ----------------------------------------------------------------------------------------
    clip = safe_open(str(Path(args.clip_dir) / "open_clip_model.safetensors"), "pt")
    clip_shapes = {k: tuple(clip.get_slice(k).get_shape()) for k in clip.keys()}
    for hf, k, rows in open_clip_text_to_hf(clip_shapes):
        shape = clip_shapes[k] if rows is None else (rows[1] - rows[0],) + clip_shapes[k][1:]

        def src(k=k, rows=rows):
            t = clip.get_tensor(k)
            return t if rows is None else t[rows[0]:rows[1]]
        entries.append(Entry("clip_text." + hf, torch.bfloat16, shape, lambda src=src: src().to(torch.bfloat16), src))

    # ---- quantized variants: every eligible weight becomes native comfy_quant fields ------------------------------------------
    keep = tuple(g for g in getattr(args, "keep_bf16", "").split(",") if g)
    weight_only = tuple(g for g in getattr(args, "weight_only", "").split(",") if g)
    for opt, groups in (("--keep-bf16", keep), ("--weight-only", weight_only)):
        if set(groups) - set(QUANT_GROUPS):
            raise SystemExit(f"{opt}: unknown group(s) {sorted(set(groups) - set(QUANT_GROUPS))}; choose from {QUANT_GROUPS}")
    int8_layers = tuple(int(i) for i in getattr(args, "w4a8_int8_layers", ",".join(map(str, W4A8_INT8_LAYERS))).split(",") if i)
    stats["quant_error"] = {}
    entries, stats["quantized"] = quantize_entries(entries, variant, dev, keep, getattr(args, "codec", "auto"), int8_layers,
                                                   stats["quant_error"], weight_only)
    quant_layout = {"keep_bf16": list(keep), "weight_only": list(weight_only), "w4a8_int8_layers": list(int8_layers),
                    "counts": stats["quantized"],
                    "convrot_groupsize": CONVROT}

    # ---- tokenizer and metadata -------------------------------------------------------------------------------------------------
    tok_bytes = (Path(args.qwen_dir) / "tokenizer.json").read_bytes()
    entries.append(Entry("tokenizer.qwen_json", torch.uint8, (len(tok_bytes),),
                         lambda: torch.frombuffer(bytearray(tok_bytes), dtype=torch.uint8)))
    prompt_ids = json.loads(Path(args.prompt_ids).read_text()) if args.prompt_ids else compute_prompt_ids(args.qwen_dir)
    config = {"jeveration": JEV_CONFIG, "qwen35_model_type": "qwen35_4b", "text_config": tc, "vision_config": vc,
              "pins": PINS}
    metadata = {"format": FORMAT, "variant": variant, "config": json.dumps(config, separators=(",", ":")),
                "prompt_ids": json.dumps(prompt_ids, separators=(",", ":")),
                "source_decoder_shares_trunk": "true" if shared else "false",
                "quant_layout": json.dumps(quant_layout, separators=(",", ":")),
                "tokenizer_qwen_sha256": hashlib.sha256(tok_bytes).hexdigest(),
                "license": "Apache-2.0 (Jeveration, Qwen3.5-4B, TA-TiTok); CLIP ViT-L/14-336 by OpenAI"}
    stats.update(n_tensors=len(entries), bytes=sum(e.nbytes for e in entries), shared_trunk=shared)
    return entries, metadata, stats


def verify_checkpoint(path, entries, metadata, args, n_checks=3):
    """reopen the file: names, dtypes, shapes, metadata; recompute a few merged weights and compare bit for bit"""
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        assert keys == {e.name for e in entries}, "tensor names differ from the plan"
        md = f.metadata()
        assert md["format"] == FORMAT and md["variant"] == metadata["variant"]
        for e in entries:
            s = f.get_slice(e.name)
            assert tuple(s.get_shape()) == e.shape, e.name
        merged = [e for e in entries if e.name.endswith(("mlp.down_proj.weight", "self_attn.q_proj.weight",
                                                         "linear_attn.in_proj_qkv.weight"))][:n_checks]
        for e in merged + [e for e in entries if e.name in ("jev.code_wide.weight", "jev.codebook")]:
            assert torch.equal(f.get_tensor(e.name), e.produce().cpu()), f"{e.name}: stored tensor differs from a recompute"
    log(f"verified {path.name}: {len(keys)} tensors, metadata ok, {len(merged)} merged weights recomputed bit-exact")


def cmd_build(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for variant in args.variants.split(","):
        entries, metadata, stats = plan_checkpoint(args, variant)
        path = out / f"jeveration_{variant}.safetensors"
        free = shutil.disk_usage(out).free
        need = stats["bytes"] + (1 << 30)
        if free < need:
            raise SystemExit(f"{out}: {free / 1e9:.1f} GB free, {need / 1e9:.1f} GB needed for {path.name}")
        log(f"building {path.name}: {stats['n_tensors']} tensors, {stats['bytes'] / 1e9:.2f} GB, "
            f"{stats['merged']} LoRA merges, dropped {len(stats['dropped'])} tensors (mtp/lm_head), "
            f"decoder trunk shared: {stats['shared_trunk']}")
        size = write_safetensors_streaming(path, entries, metadata)
        log(f"wrote {path} ({size / 1e9:.2f} GB)")
        if not args.no_verify:
            verify_checkpoint(path, entries, metadata, args)
        (out / f"jeveration_{variant}.json").write_text(json.dumps(
            {"file": path.name, "bytes": size, "n_tensors": stats["n_tensors"], "merged": stats["merged"],
             "dropped": stats["dropped"], "source_decoder_shares_trunk": stats["shared_trunk"],
             "quantized": stats["quantized"], "w4a8_int8_layers": json.loads(metadata["quant_layout"])["w4a8_int8_layers"],
             "quant_error": dict(sorted(stats["quant_error"].items(), key=lambda kv: -kv[1])),
             "sha256": sha256_file(path) if args.sha256 else None}, indent=1))


# =============================================================================================================================
# reference (fp32 gold outputs of the upstream pipeline)
# =============================================================================================================================
T2I_PROMPTS = [
    "A lone pine tree on a small island in a calm lake at dawn.",
    "A stone cottage with a thatched roof and a flower garden in the countryside.",
    "A red fox sitting in fresh snow, golden hour.",
    "A bowl of ramen with a soft-boiled egg, top view.",
    "A lighthouse on a rocky cliff under a stormy sky.",
    "A close-up portrait of an elderly fisherman with a weathered face and a knitted cap.",
    "A futuristic city skyline at night with neon reflections on wet streets.",
    "A watercolor painting of a hummingbird drinking from a purple flower.",
    "A cozy reading nook with a window seat, pillows and a stack of books.",
    "Three ripe pears on a wooden table, still life, soft window light.",
    "A snowy mountain range reflected in a clear alpine lake.",
    "A vintage red bicycle leaning against a yellow wall in a narrow street.",
    "An astronaut floating above the Earth, the sun rising behind the planet.",
    "A golden retriever puppy playing with a ball on green grass.",
    "A steaming cup of coffee with latte art on a marble counter.",
    "A medieval castle on a hill surrounded by autumn forest.",
    "An oil painting of a stormy sea with a small sailing boat.",
    "A colorful hot air balloon festival over a desert valley.",
    "A macro photo of a dewdrop on a green leaf.",
    "A Japanese garden with a red wooden bridge over a koi pond.",
    "A plate of fresh sushi on a black slate board.",
    "A cat sleeping on a sunny windowsill next to a potted plant.",
    "A misty bamboo forest with rays of light.",
    "A desert road stretching toward distant mesas at sunset.",
    "A cyberpunk street vendor cooking noodles under a glowing sign.",
    "An owl perched on a branch in a moonlit forest.",
    "A bright modern kitchen with white cabinets and a wooden island.",
    "A field of sunflowers under a blue sky with white clouds.",
    "A child flying a kite on a beach on a windy day.",
    "A pixel-art style castle with a dragon flying over it.",
    "A glass of orange juice with ice cubes and a slice of orange.",
    "A waterfall in a tropical jungle with lush green plants.",
]
I2I_CASES = [  # (task, example file, caption)
    ("hed", "hed_puppy.png", "A fluffy white Samoyed puppy smiling in a field of yellow flowers on a sunny afternoon."),
    ("hed", "hed_tulips.png", "A field of colorful tulips in bloom under a clear blue sky."),
    ("depth", "depth_pancakes.png", "A stack of fluffy pancakes with berries and maple syrup on a white plate."),
    ("colorize", "gray_pancakes.jpg", ""),
    ("colorize", "gray_burger.jpg", ""),
    ("anime", "photo_snowcabin.jpg", ""),
    ("anime", "photo_owl.jpg", ""),
    ("ghibli", "photo_valley.jpg", ""),
    ("ghibli", "photo_boathouse.jpg", ""),
    ("watercolor", "photo_chapel.jpg", ""),
    ("watercolor", "photo_croissant.jpg", ""),
    ("watercolor", "photo_waterfall.jpg", ""),
]
DENSE_CASES = ["room_1.png", "room_2.png", "room_3.png", "room_4.png"]


def cmd_reference(args):
    import numpy as np
    import torch.nn.functional as F
    from PIL import Image
    from safetensors.torch import save_file
    sys.path.insert(0, str(Path(args.code_dir).resolve()))
    from jeveration.backbone import load_backbone, load_text_tokenizer
    from jeveration.dense import assemble, resize_for_vision, to_predictions
    from jeveration.images import load_square, to_gray, to_uint8
    from jeveration.model import Jeveration
    from jeveration.pipeline import i2i_texts
    from jeveration.prompts import PromptTokenizer, SourcePromptTokenizer, build_prefix, vision_tokens
    from jeveration.random_state import sample_random_state
    from jeveration.tokenizer import ImageCodec

    torch.backends.cuda.matmul.allow_tf32 = False          # fp32 gold: no TF32
    torch.backends.cudnn.allow_tf32 = False
    devices = [torch.device(d) for d in args.devices.split(",")]
    d0, dl = devices[0], devices[-1]
    out = Path(args.out_dir)
    (out / "png").mkdir(parents=True, exist_ok=True)
    ex = Path(args.code_dir) / "examples"

    log("loading the backbone (bf16 on the CPU, then fp32 per device)")
    lm, visual = load_backbone(str(args.qwen_dir), torch.bfloat16)
    model = Jeveration(lm, visual).eval()
    lat_mean, lat_std = model.load_weights(str(Path(args.jeveration_dir) / "jeveration.pt"))
    n_layers = lm.config.num_hidden_layers
    per = math.ceil(n_layers / len(devices))
    for i, layer in enumerate(lm.layers[:n_layers]):
        layer.to(devices[min(i // per, len(devices) - 1)], torch.float32)
    lm.embed_tokens.to(d0, torch.float32)
    lm.rotary_emb.to(d0)
    lm.norm.to(dl, torch.float32)
    visual.to(d0, torch.float32)
    for m in (model.z_in, model.t_mlp, model.h_mlp, model.cond, model.dense_q_vis):
        m.to(d0)
    for p in (model.z_pos, model.mask_emb, model.dense_queries):
        p.data = p.data.to(d0)
    for m in (model.head, model.code_head, model.code_wide, model.dense_heads):
        m.to(dl)
    tok = load_text_tokenizer(str(args.qwen_dir))
    ptok, sptok = PromptTokenizer(tok), SourcePromptTokenizer(tok)
    codec = ImageCodec(str(args.tatitok_dir), str(args.clip_dir)).to(dl).float()
    codec.load_decoder(str(Path(args.jeveration_dir) / "decoder512.pt"))
    codec.load_source_decoder(str(Path(args.jeveration_dir) / "source_decoder512.pt"))
    codec.decoder.float()
    codec.source_decoder.float()
    model.set_codebook(codec.codebook, lat_mean, lat_std)

    def to(t, d):
        return t.to(d) if torch.is_tensor(t) else t

    def split_forward(x, mask, n_decision, rope_pos=None):
        """upstream backbone.backbone_forward, with each layer on its own device"""
        from transformers.masking_utils import create_causal_mask
        b, n = x.shape[:2]
        pos = torch.arange(n, device=x.device).view(1, 1, -1).expand(4, b, -1)
        block = torch.full((b, n), -1, dtype=torch.long, device=x.device)
        block[:, n - n_decision:] = 0
        full = create_causal_mask(config=lm.config, inputs_embeds=x, attention_mask=mask, past_key_values=None,
                                  position_ids=pos[0], block_sequence_ids=block)
        if isinstance(full, torch.Tensor) and full.dtype == torch.bool:
            full = full | torch.eye(n, dtype=torch.bool, device=full.device)
        linear = lm._update_linear_attn_mask(mask, None)
        pe = lm.rotary_emb(x, pos[1:] if rope_pos is None else rope_pos)
        h = x
        for i, layer in enumerate(lm.layers[:n_layers]):
            d = next(layer.parameters()).device
            m = linear if lm.config.layer_types[i] == "linear_attention" else full
            h = layer(h.to(d), position_embeddings=tuple(to(p, d) for p in pe), attention_mask=to(m, d),
                      position_ids=pos[0].to(d), past_key_values=None, use_cache=False)
        return lm.norm(h.to(dl))

    def code_logits(emb, mask, state, t, rope=None):
        """upstream model.decide + code_logits in fp32 (no autocast)"""
        tc = (model.t_mlp(t) + model.h_mlp(torch.zeros_like(t)))[:, None]
        c = model.cond(t)
        tail = model.z_in(state) + model.z_pos + tc
        if rope is not None:
            last = rope[:, :, -1].amax(0)
            cont = last[:, None] + 1 + torch.arange(tail.shape[1], device=rope.device)
            rope = torch.cat([rope, cont.unsqueeze(0).expand(3, -1, -1)], 2)
        mask = torch.cat([mask, mask.new_ones(emb.shape[0], tail.shape[1])], 1)
        h = split_forward(torch.cat([emb, tail], 1), mask, tail.shape[1], rope_pos=rope)
        proj, u = model.head(h[:, -model.n_tok:].float(), state.to(dl), c.to(dl))
        return model.code_head(proj.float()) + model.code_wide(u.float())

    def draw(logits, gen):
        probs = torch.softmax(logits.float(), -1)
        return torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=gen).view(logits.shape[0], -1)

    def decode(codes, texts, source=None, task=None):
        z = codec.codebook[codes].float().permute(0, 2, 1).unsqueeze(2)
        tg = codec.text_guidance(texts).float()
        if source is None:
            return codec.decoder(z, tg).float()
        return codec.source_decoder(z, tg, source, task).float()

    gold, meta = {}, {"t2i": [], "i2i": [], "dense": [], "devices": args.devices, "torch": torch.__version__}
    try:
        import transformers
        meta["transformers"] = transformers.__version__
    except Exception:
        pass
    with torch.no_grad():
        for i, prompt in enumerate(T2I_PROMPTS[:args.n_t2i]):
            seed = 1000 + i
            g0, gl = torch.Generator(device=d0).manual_seed(seed), torch.Generator(device=dl).manual_seed(seed)
            ids, mask = ptok([prompt])
            state, t = sample_random_state(model.mask_emb, model.codebook_std, 1, g0)
            logits = code_logits(lm.embed_tokens(ids.to(d0)), mask.to(d0), state, t)
            codes = draw(logits, gl)
            img = to_uint8(decode(codes, [prompt]))
            p = f"t2i.{i}."
            gold.update({p + "ids": ids, p + "state": state.cpu(), p + "t": t.cpu(), p + "logits": logits.cpu(),
                         p + "codes": codes.cpu(), p + "image": torch.from_numpy(np.ascontiguousarray(img))})
            Image.fromarray(img[0]).save(out / "png" / f"t2i_{i:02d}.png")
            meta["t2i"].append({"prompt": prompt, "seed": seed})
            log(f"t2i {i + 1}/{args.n_t2i}")
        for i, (task, fname, caption) in enumerate(I2I_CASES[:args.n_i2i]):
            seed = 2000 + i
            g0, gl = torch.Generator(device=d0).manual_seed(seed), torch.Generator(device=dl).manual_seed(seed)
            src = load_square(str(ex / fname))
            if task == "colorize":
                src = to_gray(src)
            instr, dec_text = i2i_texts(task, caption, 0)
            src_t = torch.from_numpy(np.asarray(src[None], dtype=np.uint8))
            vis, grid = vision_tokens(model.visual, src_t.to(d0))
            emb, mask, rope = build_prefix(model.lm, sptok, vis, grid, [sptok.encode(instr)])
            state, t = sample_random_state(model.mask_emb, model.codebook_std, 1, g0)
            logits = code_logits(emb, mask, state, t, rope)
            codes = draw(logits, gl)
            cond = src_t.permute(0, 3, 1, 2).float().div(255).to(dl)
            task_id = torch.tensor([JEV_CONFIG["decoder_task_id"][task]], device=dl)
            img = to_uint8(decode(codes, [dec_text], cond, task_id))
            p = f"i2i.{i}."
            gold.update({p + "source": src_t, p + "state": state.cpu(), p + "t": t.cpu(), p + "logits": logits.cpu(),
                         p + "codes": codes.cpu(), p + "image": torch.from_numpy(np.ascontiguousarray(img))})
            Image.fromarray(img[0]).save(out / "png" / f"i2i_{i:02d}_{task}.png")
            meta["i2i"].append({"task": task, "file": fname, "caption": caption, "instruction": instr,
                                "decoder_text": dec_text, "seed": seed})
            log(f"i2i {i + 1}/{args.n_i2i} ({task})")
        cfg = JEV_CONFIG
        gh, gw = (s // cfg["dense_cell"] for s in cfg["dense_input_hw"])
        for i, fname in enumerate(DENSE_CASES[:args.n_dense]):
            im = torch.from_numpy(np.asarray(Image.open(ex / fname).convert("RGB"), dtype=np.uint8))[None]
            x = resize_for_vision(im.to(d0))
            vis, grid = vision_tokens(model.visual, x)
            assert grid == (gh, gw), grid
            gold[f"dense.{i}.image"] = im
            for task, instr in cfg["dense_instructions"].items():
                emb, mask, rope = build_prefix(model.lm, sptok, vis, grid, [sptok.encode(instr, cut=False)])
                q = model.dense_queries.unsqueeze(0) + model.dense_q_vis(vis.float())
                xin = torch.cat([emb, q], 1)
                m = torch.cat([mask, mask.new_ones(1, gh * gw)], 1)
                row = torch.arange(gh, device=d0).repeat_interleave(gw)
                col = torch.arange(gw, device=d0).repeat(gh)
                t_ = (rope[:, :, -1].amax(0) + 1)[:, None].expand(-1, gh * gw)
                img_start = len(sptok.head_ids)
                cells = torch.stack([t_, (img_start + row).expand(1, -1), (img_start + col).expand(1, -1)])
                hq = split_forward(xin, m, gh * gw, rope_pos=torch.cat([rope, cells], 2))[:, -gh * gw:].float()
                o = assemble(model.dense_heads[task](hq), gh, gw, cfg["dense_sub"], cfg["dense_channels"][task])
                raw = F.interpolate(o.float(), size=tuple(im.shape[1:3]), mode="bilinear", align_corners=False)
                gold[f"dense.{i}.{task}.raw"] = raw.cpu()
                gold[f"dense.{i}.{task}.pred"] = to_predictions(task, raw).float().cpu()
            meta["dense"].append({"file": fname})
            log(f"dense {i + 1}/{args.n_dense}")
    save_file({k: v.contiguous() for k, v in gold.items()}, str(out / "reference.safetensors"),
              metadata={"format": "jeveration-reference-v1", "precision": "fp32, no autocast, no TF32"})
    (out / "reference.json").write_text(json.dumps(meta, indent=1))
    log(f"wrote {out / 'reference.safetensors'} ({sum(v.numel() * v.element_size() for v in gold.values()) / 1e6:.0f} MB)")


# =============================================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, need_qwen=True):
        p.add_argument("--jeveration-dir", required=True)
        p.add_argument("--qwen-dir", required=need_qwen)
        p.add_argument("--tatitok-dir")
        p.add_argument("--clip-dir")
        p.add_argument("--out-dir", required=True)

    p = sub.add_parser("inspect")
    common(p, need_qwen=False)
    p.add_argument("--verify-sha", action="store_true")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("build")
    common(p)
    p.add_argument("--variants", default="bf16", help=f"comma list of {VARIANTS}")
    p.add_argument("--keep-bf16", default="", help=f"comma list of groups to leave unquantized: {QUANT_GROUPS}")
    p.add_argument("--weight-only", default="",
                   help=f"comma list of groups whose layers multiply in the compute dtype (int8/int4 weights, no "
                        f"activation quantization): {QUANT_GROUPS}")
    p.add_argument("--w4a8-int8-layers", default=",".join(map(str, W4A8_INT8_LAYERS)),
                   help="language-model layers whose MLP and DeltaNet projections stay int8 in w4a8_convrot")
    p.add_argument("--codec", choices=("auto", "pure"), default="auto", help="pure: skip comfy_kitchen (bit-exact codec)")
    p.add_argument("--merge-device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--prompt-ids", help="JSON of chat-template ids (default: computed with transformers)")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--sha256", action="store_true", help="hash the written file (slow)")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("reference")
    common(p)
    p.add_argument("--code-dir", required=True)
    p.add_argument("--devices", default="cuda:0,cuda:1")
    p.add_argument("--n-t2i", type=int, default=len(T2I_PROMPTS))
    p.add_argument("--n-i2i", type=int, default=len(I2I_CASES))
    p.add_argument("--n-dense", type=int, default=len(DENSE_CASES))
    p.set_defaults(fn=cmd_reference)

    args = ap.parse_args(argv)
    if args.cmd in ("build", "reference"):
        missing = [n for n in ("tatitok_dir", "clip_dir") if not getattr(args, n)]
        if missing:
            ap.error("needs " + ", ".join("--" + m.replace("_", "-") for m in missing))
    return args.fn(args)


if __name__ == "__main__":
    main()
