#!/usr/bin/env python3
"""Sensitivity sweep: which part of Jeveration does quantization hurt, and is it the weights or the activations?

Loads the bf16 checkpoint once and quantizes every weight the variant would quantize, once, in memory (the build's
codec, from the bf16 values). Then, per configuration, it builds the model through the pack loader with only the chosen
weights quantized and runs the reference cases with the reference's random states: code KL for text to image and image
to image, and the dense maps. The decoders are not run (their PSNR is gated separately), so the codec root is not
loaded and `decoder` / `clip_text` do not take part.

Configurations (comma list for --configs):
    none            nothing quantized (must match the bf16 baseline)
    all             every eligible weight, as in the build
    all-<tag>       every eligible weight except those with <tag>
    <tag>           only the weights with <tag>
    ...:w           weight-only: the quantized weight is dequantized to bf16, so activations are not quantized
Tags: embed, lm, vision, head; lm.attn (8 full-attention layers), lm.deltanet, lm.mlp; lm.L00-07 ... lm.L24-31; int8, w4a8.

    python sweep_jeveration.py --comfy-root ComfyUI --checkpoint jeveration_bf16.safetensors --reference-dir reference
"""
import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIGS = ("none,all,all-vision,all-vision:w,embed,lm,lm:w,lm.attn,lm.deltanet,lm.mlp,"
                   "lm.L00-07,lm.L08-15,lm.L16-23,lm.L24-31,vision,head")
STYLE = ("anime", "ghibli", "watercolor")


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def weight_tags(Q, name, variant):
    """-> the tags of a weight the variant quantizes, else None"""
    qk = Q.quant_kind(name, variant)
    if qk is None:
        return None
    group, kind = qk
    tags = {group, kind}
    if group == "lm" and name.startswith("lm.model.layers."):
        parts = name.split(".")
        layer, sub = int(parts[3]), parts[4]
        tags.add("lm." + {"self_attn": "attn", "linear_attn": "deltanet", "mlp": "mlp"}[sub])
        lo = layer // 8 * 8
        tags.add(f"lm.L{lo:02d}-{lo + 7:02d}")
    return tags


def selector(config):
    """config -> (predicate over a weight's tags, weight_only)"""
    spec, _, mode = config.partition(":")
    if mode not in ("", "w"):
        raise SystemExit(f"{config}: unknown mode {mode!r}")
    if spec == "none":
        pred = lambda tags: False                                    # noqa: E731
    elif spec == "all":
        pred = lambda tags: True                                     # noqa: E731
    elif spec.startswith("all-"):
        pred = lambda tags, x=spec[4:]: x not in tags                # noqa: E731
    else:
        pred = lambda tags, x=spec: x in tags                        # noqa: E731
    return pred, mode == "w"


def compose(Q, base_sd, qcache, pred, weight_only):
    """the bf16 state dict with the selected weights replaced by their quantized fields (or dequantized weights)"""
    import torch
    sd, n = dict(base_sd), 0
    for name, (tags, kind, fields) in qcache.items():
        if not pred(tags):
            continue
        n += 1
        del sd[name]
        if weight_only:
            rot = Q.dequant_rotated(fields, kind)
            r, k = rot.shape
            w = (rot.view(r, k // Q.CONVROT, Q.CONVROT) @ Q.hadamard(Q.CONVROT, rot.device)).reshape(r, k)
            sd[name] = w.to(base_sd[name].dtype)
        else:
            sd.update({name[:-len("weight")] + f: v for f, v in fields.items()})
    return sd, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-root", required=True)
    ap.add_argument("--checkpoint", required=True, help="the bf16 comfy-jeveration-v1 file")
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--variant", choices=("int8_convrot", "w4a8_convrot"), default="int8_convrot")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--max-t2i", type=int, default=8)
    ap.add_argument("--max-i2i", type=int, default=1 << 30)
    ap.add_argument("--max-dense", type=int, default=2)
    ap.add_argument("--quant-device", default="cuda:0")
    ap.add_argument("--codec", choices=("auto", "pure"), default="auto")
    ap.add_argument("--out", default="sweep.json")
    args = ap.parse_args(argv)

    for p in (str(Path(args.comfy_root).resolve()), str(HERE.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    from safetensors.torch import load_file
    import comfy.model_management as mm
    import comfy.utils
    from jeveration import loader
    Q = _module("quantize_jeveration", HERE / "quantize_jeveration.py")
    V = _module("validate_jeveration", HERE / "validate_jeveration.py")
    log = V.log

    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    selectors = {c: selector(c) for c in configs}
    gold = load_file(str(Path(args.reference_dir) / "reference.safetensors"))
    meta = json.loads((Path(args.reference_dir) / "reference.json").read_text())

    t0 = time.time()
    base = comfy.utils.load_torch_file(args.checkpoint, safe_load=True)
    qdev = torch.device(args.quant_device)
    qcache = {}
    for name, t in base.items():
        tags = weight_tags(Q, name, args.variant)
        if tags is None:
            continue
        kind = "w4a8" if "w4a8" in tags else "int8"
        fields = (Q.quant_int8 if kind == "int8" else Q.quant_w4a8)(t.to(qdev, torch.float32), args.codec)
        qcache[name] = (tags, kind, {f: v.cpu() for f, v in fields.items()})
    counts = {}
    for tags, kind, _ in qcache.values():
        for tag in tags:
            counts[tag] = counts.get(tag, 0) + 1
    log(f"loaded and quantized {len(qcache)} weights ({args.variant}) in {time.time() - t0:.0f}s; per tag: "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))

    results = []
    for config in configs:
        pred, weight_only = selectors[config]
        sd, n = compose(Q, base, qcache, pred, weight_only)
        t1 = time.time()
        model = loader.load_jeveration(args.checkpoint, dtype=dtype, components=("core", "vision"), state_dict=sd)
        log(f"--- {config}: {n} weights {'dequantized (weight-only)' if weight_only else 'quantized'}")
        rows = V.evaluate(model, gold, meta, args.max_t2i, args.max_i2i, args.max_dense, decode=False)
        s = V.summarize(rows)
        style = [r["kl"] for r in rows["i2i"] if r["task"] in STYLE]
        other = [r["kl"] for r in rows["i2i"] if r["task"] not in STYLE]
        res = {"config": config, "n_weights": n, "t2i_kl": s["t2i_kl"], "i2i_kl": s["i2i_kl"],
               "i2i_style_kl": sum(style) / len(style) if style else None,
               "i2i_control_kl": sum(other) / len(other) if other else None,
               "seg_miou_gap": s["seg_miou_gap"], "depth_mae_m": s["depth_mae_m"], "normal_deg": s["normal_deg"],
               "seconds": round(time.time() - t1), "rows": rows}
        results.append(res)
        Path(args.out).write_text(json.dumps({"variant": args.variant, "checkpoint": Path(args.checkpoint).name,
                                              "device": torch.cuda.get_device_name(qdev) if qdev.type == "cuda" else "cpu",
                                              "compute_dtype": args.dtype, "results": results}, indent=1))
        del model, sd
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    def f(v, d=4):
        return "-" if v is None else f"{v:.{d}f}"
    log(f"{'config':16} {'weights':>7} {'T2I KL':>8} {'I2I KL':>8} {'style':>8} {'control':>8} {'seg gap':>8} "
        f"{'depth m':>8} {'normal':>7}")
    for r in results:
        log(f"{r['config']:16} {r['n_weights']:7d} {f(r['t2i_kl']):>8} {f(r['i2i_kl']):>8} {f(r['i2i_style_kl']):>8} "
            f"{f(r['i2i_control_kl']):>8} {f(r['seg_miou_gap'], 2):>8} {f(r['depth_mae_m']):>8} {f(r['normal_deg'], 2):>7}")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
