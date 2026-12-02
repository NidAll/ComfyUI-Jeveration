#!/usr/bin/env python3
"""Validate a comfy-jeveration-v1 checkpoint, run through this pack's ComfyUI runtime, against the fp32 reference.

The reference (`quantize_jeveration.py reference`) recorded the random state of every case, so the pack's decision step
is fed the same state and its code logits are compared directly; no RNG has to match.

    text to image    code KL(gold || ours) and top-1 agreement per position; prompt token ids must match
    image to image   the same, plus the instruction and decoder texts must match
    decoders         our decoders on the gold codes vs the gold images (PSNR, uint8)
    dense            seg agreement mIoU / pixel share, depth MAE (m), normal mean angle (deg), all vs the fp32 maps

Gates (plan section 7): code KL and decoder PSNR block; the dense gates are advisory (the reference images carry no
labels, so they bound the distance to the fp32 maps instead of a metric delta). Exit status 1 when a blocking gate fails.

    python validate_jeveration.py --comfy-root ComfyUI --checkpoint jeveration_int8_convrot.safetensors \
        --reference-dir reference --out report_int8_convrot.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

GATES = {  # variant: (code KL, decoder PSNR dB or None, seg mIoU gap pts, depth MAE m, normal deg)
    "bf16": (0.02, None, 0.3, 0.005, 0.3),
    "int8_convrot": (0.04, 40.0, 1.0, 0.01, 0.7),
    "w4a8_convrot": (0.10, 40.0, 2.0, 0.02, 1.5),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def psnr(a_u8, b_u8):
    """dB, capped at 100 (identical images)"""
    mse = (a_u8.float() - b_u8.float()).pow(2).mean().item()
    return min(100.0, 10 * math.log10(255.0 ** 2 / mse)) if mse else 100.0


def code_stats(gold, ours):
    import torch
    lg, lo = torch.log_softmax(gold.float(), -1), torch.log_softmax(ours.float().to(gold.device), -1)
    kl = (lg.exp() * (lg - lo)).sum(-1).mean().item()
    top1 = (gold.argmax(-1) == ours.argmax(-1).to(gold.device)).float().mean().item()
    return kl, top1


def miou(pred, gold, n_cls):
    ious = []
    for c in range(n_cls):
        p, g = pred == c, gold == c
        union = (p | g).sum().item()
        if union:
            ious.append((p & g).sum().item() / union)
    return 100.0 * sum(ious) / max(len(ious), 1)


def evaluate(model, gold, meta, max_t2i=1 << 30, max_i2i=1 << 30, max_dense=1 << 30, png=None, decode=True):
    """run the pack runtime on the reference cases -> {"t2i": [...], "i2i": [...], "dense": [...]} per-case rows.
    decode=False skips the decoders (code KL and dense only)."""
    import torch
    from jeveration import pipeline as P
    rows = {"t2i": [], "i2i": [], "dense": []}
    if png:
        png = Path(png)
        png.mkdir(parents=True, exist_ok=True)


    def save(img_f, gold_u8, name):
        if png is None:
            return
        from PIL import Image
        ours = (img_f[0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        Image.fromarray(__import__("numpy").concatenate([gold_u8[0].numpy(), ours], 1)).save(png / f"{name}.png")

    def to_u8(img_f):
        return (img_f.clamp(0, 1) * 255).round().to(torch.uint8)

    with torch.inference_mode():
        p = model.prompt_ids
        for i, case in enumerate(meta["t2i"][:max_t2i]):
            k = f"t2i.{i}."
            ids = p["t2i_head"] + P.qwen_ids(model, case["prompt"]) + p["t2i_tail"]
            gids = gold[k + "ids"][0].tolist()
            _, logits, _, _ = P.text_to_image_codes(model, case["prompt"], 1, None, state=gold[k + "state"], t=gold[k + "t"])
            kl, top1 = code_stats(gold[k + "logits"], logits.cpu())
            r = {"kl": kl, "top1": top1, "ids_match": ids == gids}
            if decode:
                img = P.decode(model, gold[k + "codes"], [case["prompt"]])
                r["psnr"] = psnr(to_u8(img), gold[k + "image"])
            rows["t2i"].append(r)
            if decode:
                save(img, gold[k + "image"], f"t2i_{i:02d}")
            log(f"t2i {i}: KL {kl:.4f}  top-1 {top1:.3f}" + (f"  decoder PSNR {r['psnr']:.1f} dB" if decode else "")
                + ("" if r["ids_match"] else "  IDS DIFFER"))
        for i, case in enumerate(meta["i2i"][:max_i2i]):
            k = f"i2i.{i}."
            task = case["task"]
            ins, dec = P.i2i_texts(model.settings, task, case["caption"], 0)
            src = gold[k + "source"]
            _, logits, _, _ = P.image_to_image_codes(model, src[0], case["instruction"], 1, None,
                                                     state=gold[k + "state"], t=gold[k + "t"])
            kl, top1 = code_stats(gold[k + "logits"], logits.cpu())
            r = {"task": task, "kl": kl, "top1": top1, "texts_match": (ins, dec) == (case["instruction"], case["decoder_text"])}
            if decode:
                img = P.decode(model, gold[k + "codes"], [case["decoder_text"]], src, [model.settings["decoder_task_id"][task]])
                r["psnr"] = psnr(to_u8(img), gold[k + "image"])
            rows["i2i"].append(r)
            if decode:
                save(img, gold[k + "image"], f"i2i_{i:02d}_{task}")
            log(f"i2i {i} ({task}): KL {kl:.4f}  top-1 {top1:.3f}" + (f"  decoder PSNR {r['psnr']:.1f} dB" if decode else "")
                + ("" if r["texts_match"] else "  TEXTS DIFFER"))
        n_cls = model.settings["dense_channels"]["seg"]
        for i, case in enumerate(meta["dense"][:max_dense]):
            k = f"dense.{i}."
            raw = P.dense_predict(model, gold[k + "image"][0], list(model.settings["dense_channels"]))
            seg = P.to_predictions("seg", raw["seg"])
            gseg = gold[k + "seg.pred"].long()
            dep, gdep = P.to_predictions("depth", raw["depth"]), gold[k + "depth.pred"]
            nor, gnor = P.to_predictions("normal", raw["normal"]), gold[k + "normal.pred"]
            ang = torch.rad2deg(torch.acos((nor * gnor).sum(-1).clamp(-1, 1))).mean().item()
            r = {"seg_miou_vs_fp32": miou(seg, gseg, n_cls), "seg_pixel_agreement": (seg == gseg).float().mean().item(),
                 "depth_mae_m": (dep - gdep).abs().mean().item(),
                 "depth_absrel": ((dep - gdep).abs() / gdep.clamp(min=1e-3)).mean().item(), "normal_deg": ang}
            rows["dense"].append(r)
            log(f"dense {i}: seg mIoU vs fp32 {r['seg_miou_vs_fp32']:.2f}  depth MAE {r['depth_mae_m']:.4f} m  "
                f"normals {ang:.2f} deg")

    return rows


def summarize(rows):
    """per-case rows -> the summary numbers"""
    def mean(rows, key):
        vals = [r[key] for r in rows if key in r and math.isfinite(r[key])]
        return sum(vals) / len(vals) if vals else None


    return {"t2i_kl": mean(rows["t2i"], "kl"), "t2i_top1": mean(rows["t2i"], "top1"),
            "i2i_kl": mean(rows["i2i"], "kl"), "i2i_top1": mean(rows["i2i"], "top1"),
            "decoder_psnr": mean(rows["t2i"] + rows["i2i"], "psnr"),
            "decoder_psnr_min": min([r["psnr"] for r in rows["t2i"] + rows["i2i"] if "psnr" in r], default=None),
            "seg_miou_gap": None if not rows["dense"] else 100 - mean(rows["dense"], "seg_miou_vs_fp32"),
            "depth_mae_m": mean(rows["dense"], "depth_mae_m"), "normal_deg": mean(rows["dense"], "normal_deg"),
            "ids_match": all(r["ids_match"] for r in rows["t2i"]), "texts_match": all(r["texts_match"] for r in rows["i2i"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-root", required=True, help="a ComfyUI checkout (its `comfy` package is imported)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--reference-dir", required=True, help="holds reference.safetensors and reference.json")
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="bf16",
                    help="compute dtype; bf16 is the dtype the gates were set for")
    ap.add_argument("--max-t2i", type=int, default=1 << 30)
    ap.add_argument("--max-i2i", type=int, default=1 << 30)
    ap.add_argument("--max-dense", type=int, default=1 << 30)
    ap.add_argument("--png-dir", default=None, help="write our decodes of the gold codes next to the gold images")
    ap.add_argument("--out", default="report.json")
    args = ap.parse_args(argv)

    pack = Path(__file__).resolve().parents[1]
    for p in (str(Path(args.comfy_root).resolve()), str(pack)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    from safetensors.torch import load_file
    from jeveration import loader, pipeline as P

    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = {"auto": None, "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    ref_dir = Path(args.reference_dir)
    gold = load_file(str(ref_dir / "reference.safetensors"))
    meta = json.loads((ref_dir / "reference.json").read_text())

    t0 = time.time()
    model = loader.load_jeveration(args.checkpoint, dtype=dtype)
    variant = model.variant
    log(f"loaded {model.name} ({variant}, compute {model.dtype}) in {time.time() - t0:.0f}s")
    dev = model.load_device
    cap = torch.cuda.get_device_capability(dev) if dev.type == "cuda" else None
    report = {"checkpoint": model.name, "variant": variant, "compute_dtype": str(model.dtype).replace("torch.", ""),
              "device": torch.cuda.get_device_name(dev) if cap else str(dev), "capability": cap,
              "w4a8_matmul": ("int8 activations (native)" if cap and cap >= (8, 0) else "dequantized weights (fallback)")
              if variant == "w4a8_convrot" else None,
              "torch": torch.__version__, "t2i": [], "i2i": [], "dense": []}
    report.update(evaluate(model, gold, meta, args.max_t2i, args.max_i2i, args.max_dense, args.png_dir))

    kl_g, psnr_g, seg_g, dep_g, nor_g = GATES.get(variant, GATES["w4a8_convrot"])
    s = summarize(report)
    gates = {"t2i_kl": (s["t2i_kl"], "<=", kl_g, True), "i2i_kl": (s["i2i_kl"], "<=", kl_g, True),
             "decoder_psnr": (s["decoder_psnr"], ">=", psnr_g, True),
             "seg_miou_gap": (s["seg_miou_gap"], "<=", seg_g, False), "depth_mae_m": (s["depth_mae_m"], "<=", dep_g, False),
             "normal_deg": (s["normal_deg"], "<=", nor_g, False)}
    verdict = {}
    for name, (v, op, lim, blocking) in gates.items():
        ok = None if v is None or lim is None else (v <= lim if op == "<=" else v >= lim)
        verdict[name] = {"value": v, "limit": lim, "pass": ok, "blocking": blocking}
    passed = s["ids_match"] and s["texts_match"] and all(g["pass"] is not False for g in verdict.values() if g["blocking"])
    report.update(summary=s, gates=verdict, passed=passed)
    Path(args.out).write_text(json.dumps(report, indent=1))
    log("summary: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    for name, g in verdict.items():
        mark = "skip" if g["pass"] is None else ("pass" if g["pass"] else ("FAIL" if g["blocking"] else "advisory fail"))
        log(f"  gate {name}: {g['value']} vs {g['limit']} -> {mark}")
    log(f"{'PASSED' if passed else 'FAILED'} -> {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
