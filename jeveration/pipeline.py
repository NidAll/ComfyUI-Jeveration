"""The released checkpoint's tasks, each one backbone pass after a (cached) prefix.

    text_to_image    prompt -> 128 codes -> plain decoder (reads the prompt through CLIP)
    image_to_image   source + instruction -> 128 codes -> source decoder (reads a text and the source image)
    dense_predict    picture + task instruction -> 18 x 24 spatial queries -> segmentation / depth / normals

Random draws follow the reference order (rand mask, randint codes, randn noise, then one multinomial over every code)
from one generator per call. seed_mode "comfy" draws on the CPU (the same on every machine); "upstream" draws on the
compute device like the reference pipeline.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .backbone import backbone_step, text_positions
from .heads import cast


# ---- inputs ------------------------------------------------------------------------------------------------------------
def make_generator(seed, seed_mode, device):
    dev = torch.device("cpu") if seed_mode == "comfy" else torch.device(device)
    return torch.Generator(device=dev).manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)


def random_state(model, batch, generator, rho=C.MASK_PROB, sigma=C.STATE_NOISE):
    """-> (state [B, N, C] fp32, masked share t [B]) on the generator's device"""
    dev, n = generator.device, C.NUM_CODES
    heads = model.core.jev
    cb = heads.codebook_std(dev)
    mask_emb = cast(heads.mask_emb, torch.float32, dev)
    masked = torch.rand(batch, n, generator=generator, device=dev) < rho
    codes = torch.randint(0, cb.shape[0], (batch, n), generator=generator, device=dev)
    state = torch.where(masked.unsqueeze(-1), mask_emb.view(1, 1, -1).expand(batch, n, -1), cb[codes])
    state = math.sqrt(1 - sigma ** 2) * state + sigma * torch.randn(state.shape, generator=generator, device=dev)
    return state, masked.float().mean(1)


def sample_codes(logits, generator, temperature=1.0, top_k=0):
    """logits [B, N, K] -> codes [B, N] (one multinomial over all positions, on the generator's device)"""
    b, n, k = logits.shape
    lg = logits.float().to(generator.device)
    if temperature != 1.0:
        lg = lg / max(temperature, 1e-4)
    if top_k and top_k < k:
        kth = lg.topk(top_k, -1).values[..., -1:]
        lg = lg.masked_fill(lg < kth, float("-inf"))
    probs = torch.softmax(lg, -1)
    return torch.multinomial(probs.view(-1, k), 1, generator=generator).view(b, n)


def qwen_ids(model, text, cut=True):
    ids = model.tokenizer.encode(text, add_special_tokens=False).ids
    return ids[:C.MAX_PROMPT_TOKENS] if cut else ids


def clip_ids(model, texts, device):
    """open_clip tokenization: [SOT] text [EOT], cut to 77 with EOT last, padded with 0 -> [B, 77]"""
    tok = model.clip_tokenizer()
    rows = []
    for t in texts:
        ids = [C.CLIP_SOT] + tok(t, add_special_tokens=False)["input_ids"] + [C.CLIP_EOT]
        if len(ids) > C.CLIP_CONTEXT:
            ids = ids[:C.CLIP_CONTEXT]
            ids[-1] = C.CLIP_EOT
        rows.append(ids + [C.CLIP_PAD] * (C.CLIP_CONTEXT - len(ids)))
    return torch.tensor(rows, dtype=torch.long, device=device)


def i2i_texts(settings, task, caption="", wording=0):
    """-> (instruction the generator reads, text the decoder reads)"""
    styles = settings.get("style_instructions", {})
    if task in styles:
        return settings.get("style_prefix", "Edit the image: ") + styles[task], styles[task]
    ins = settings["i2i_instructions"][task][min(int(wording), 2)]
    return (ins.replace("{cap}", caption), caption) if "{cap}" in ins else (ins, ins)


def to_uint8_square(image, size=C.IMAGE_SIZE):
    """ComfyUI IMAGE [H, W, 3] float in [0, 1] -> uint8 [size, size, 3]: shorter side to size (bicubic), centre crop"""
    from PIL import Image
    im = Image.fromarray((image.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8))
    w, h = im.size
    if (w, h) != (size, size):
        s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        l, t = (im.size[0] - size) // 2, (im.size[1] - size) // 2
        im = im.crop((l, t, l + size, t + size))
    return torch.from_numpy(np.asarray(im, dtype=np.uint8).copy())


def patchify(x, patch=16, merge=2, temporal=2):
    """uint8 [B, H, W, 3] -> vision-tower input [B*gh*gw, 3*t*p*p] in [-1, 1] and grid_thw [B, 3]"""
    b, h, w, _ = x.shape
    gh, gw = h // patch, w // patch
    v = x.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
    v = v.reshape(b, 3, gh // merge, merge, patch, gw // merge, merge, patch).permute(0, 2, 5, 3, 6, 1, 4, 7)
    v = v.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1).reshape(b * gh * gw, 3 * temporal * patch * patch)
    return v, torch.tensor([[1, gh, gw]] * b, dtype=torch.long)


# ---- passes ------------------------------------------------------------------------------------------------------------
def vision_tokens(model, images_u8):
    """uint8 [B, H, W, 3] (sides multiples of 32) -> visual tokens [B, gh*gw, hidden], (gh, gw)"""
    b, h, w, _ = images_u8.shape
    dev = model.load_vision(b * (h // 16) * (w // 16))
    pv, thw = patchify(images_u8)
    out = model.vision.lm.visual(pv.to(dev, torch.float32), thw.to(dev))
    gh, gw = h // 32, w // 32
    return out.view(b, gh * gw, -1), (gh, gw)


def embed(model, ids, device):
    return model.core.lm.model.embed_tokens(torch.tensor([ids], dtype=torch.long, device=device), out_dtype=model.dtype)


def image_prefix_head(model, vis, grid, device):
    """[chat head][visual tokens][end of vision] -> (embeddings [1, L, H], positions [3, L], next text position,
    first image position)"""
    p = model.prompt_ids
    head, mid = embed(model, p["src_head"], device), embed(model, p["src_mid"], device)
    s = len(p["src_head"])
    gh, gw = grid
    row = torch.arange(gh, device=device).repeat_interleave(gw)
    col = torch.arange(gw, device=device).repeat(gh)
    img_pos = torch.stack([torch.full_like(row, s), s + row, s + col])
    after = s + max(gh, gw)
    pos = torch.cat([text_positions(0, s, device), img_pos, text_positions(after, len(p["src_mid"]), device)], 1)
    x = torch.cat([head, vis.to(model.dtype), mid], 1)
    return x, pos, after + len(p["src_mid"]), s


def decide(model, prefix_state, next_pos, batch, generator, temperature=1.0, top_k=0, state=None, t=None):
    """the decision step after a cached prefix -> (codes [B, N], logits [B, N, K] fp32, state, t)"""
    dev = model.load_device
    if state is None:
        state, t = random_state(model, batch, generator)
    state, t = state.to(dev, torch.float32), t.to(dev, torch.float32)
    heads = model.core.jev
    tail = heads.decision_inputs(state, t, model.dtype)
    pos = text_positions(next_pos, tail.shape[1], dev)
    h, _ = backbone_step(model.core.lm.model, tail, pos, prefix_state.expand(state.shape[0]), causal=False)
    logits = heads.code_logits(h, state, t, model.dtype)
    codes = sample_codes(logits, generator, temperature, top_k) if generator is not None else None
    return codes, logits, state, t


def text_to_image_codes(model, prompt, batch, generator, temperature=1.0, top_k=0, state=None, t=None):
    p = model.prompt_ids
    ids = p["t2i_head"] + qwen_ids(model, prompt) + p["t2i_tail"]
    dev = model.load_core(len(ids) + C.NUM_CODES * batch)
    _, st = backbone_step(model.core.lm.model, embed(model, ids, dev), text_positions(0, len(ids), dev), None, causal=True)
    return decide(model, st, len(ids), batch, generator, temperature, top_k, state, t)


def image_to_image_codes(model, source_u8, instruction, batch, generator, temperature=1.0, top_k=0, state=None, t=None):
    vis, grid = vision_tokens(model, source_u8[None])
    ins = qwen_ids(model, instruction)
    dev = model.load_core(300 + len(ins) + C.NUM_CODES * batch)
    x, pos, nxt, _ = image_prefix_head(model, vis.to(dev), grid, dev)
    tail_ids = ins + model.prompt_ids["src_tail"]
    x = torch.cat([x, embed(model, tail_ids, dev)], 1)
    pos = torch.cat([pos, text_positions(nxt, len(tail_ids), dev)], 1)
    _, st = backbone_step(model.core.lm.model, x, pos, None, causal=True)
    return decide(model, st, nxt + len(tail_ids), batch, generator, temperature, top_k, state, t)


def decode(model, codes, texts, source_u8=None, task_ids=None):
    """codes [B, N] + decoder texts (+ uint8 sources [B, 512, 512, 3] and task ids) -> images [B, 512, 512, 3] in [0, 1]"""
    b = codes.shape[0]
    dev = model.load_device
    z = cast(model.core.jev.codebook, torch.float32, dev)[codes.to(dev)]           # [B, N, C]; fp16 storage, as trained
    dev = model.load_codec(b)
    z = z.to(dev)
    text = model.codec.text_guidance(clip_ids(model, texts, dev), model.dtype)
    src = task = None
    if source_u8 is not None:
        src = source_u8.to(dev).permute(0, 3, 1, 2).float().div(255)
        task = torch.as_tensor(task_ids, dtype=torch.long, device=dev)
    img = model.codec.decode(z, text, model.dtype, src, task)
    return img.clamp(0, 1).permute(0, 2, 3, 1).float().cpu()


def dense_predict(model, image_u8, tasks):
    """uint8 [H, W, 3] -> {task: raw map [1, C, H, W] fp32}; the vision tower and the shared prefix run once"""
    h0, w0 = image_u8.shape[:2]
    x = F.interpolate(image_u8[None].permute(0, 3, 1, 2).float(), size=C.DENSE_INPUT_HW, mode="bilinear", align_corners=False)
    x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    vis, grid = vision_tokens(model, x)
    heads = model.core.jev
    assert grid == heads.dense_grid, f"grid {grid}, the model has {heads.dense_grid} spatial queries"
    n_q = grid[0] * grid[1]
    dev = model.load_core(2 * n_q + 100)
    vis = vis.to(dev)
    prefix, pos, nxt, img_start = image_prefix_head(model, vis, grid, dev)
    lm = model.core.lm.model
    _, st0 = backbone_step(lm, prefix, pos, None, causal=True)
    instructions = model.settings.get("dense_instructions", C.DENSE_INSTRUCTIONS)
    q = heads.dense_inputs(vis, model.dtype)
    gh, gw = grid
    row = torch.arange(gh, device=dev).repeat_interleave(gw)
    col = torch.arange(gw, device=dev).repeat(gh)
    out = {}
    for task in tasks:
        tail_ids = qwen_ids(model, instructions[task], cut=False) + model.prompt_ids["src_tail"]
        _, st = backbone_step(lm, embed(model, tail_ids, dev), text_positions(nxt, len(tail_ids), dev), st0, causal=True)
        cells = torch.stack([torch.full_like(row, nxt + len(tail_ids)), img_start + row, img_start + col])
        hq, _ = backbone_step(lm, q, cells, st, causal=False)
        raw = heads.dense_readout(task, hq)
        out[task] = F.interpolate(raw, size=(h0, w0), mode="bilinear", align_corners=False).float().cpu()
    return out


def to_predictions(task, raw):
    """raw [B, C, H, W] -> seg class index [B, H, W] / depth meters [B, H, W] / unit normals [B, H, W, 3]"""
    if task == "seg":
        return raw.argmax(1)
    if task == "depth":
        return raw[:, 0].clamp(-5, 5).exp()
    return F.normalize(raw.permute(0, 2, 3, 1), dim=-1)


def seg_view(seg, picture=None):
    out = C.PALETTE[seg.numpy()].astype(np.float32)
    if picture is not None:
        out = 0.85 * out + 0.15 * picture
    return torch.from_numpy(out / 255.0).float()


def depth_view(depth):
    d = depth.numpy()
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    v = np.clip((d - lo) / max(float(hi - lo), 1e-3), 0, 1) * (len(C.DEPTH_RAMP) - 1)
    i = np.minimum(v.astype(int), len(C.DEPTH_RAMP) - 2)
    f = (v - i)[..., None]
    return torch.from_numpy((C.DEPTH_RAMP[i] * (1 - f) + C.DEPTH_RAMP[i + 1] * f) / 255.0).float()


def normal_view(normal):
    return ((normal.clamp(-1, 1) + 1) / 2).float()
