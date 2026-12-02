#!/usr/bin/env python3
"""Write notebooks/kaggle_quantize_jeveration.ipynb with the conversion script, the validator and the pack runtime
embedded byte-identically.

Run after every change to scripts/*.py or jeveration/*.py:  python tools/build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_quantize_jeveration.ipynb"
SWEEP_NOTEBOOK = ROOT / "notebooks" / "kaggle_sweep_jeveration.ipynb"
EMBED_MARK = "PACK_FILES = "
COMFY_COMMIT = "89f6f3d5e3c60deb13d82573bd1aeb85908f12e7"


def pack_files():
    """-> {relative path: source} of every file the notebook writes"""
    files = ["scripts/quantize_jeveration.py", "scripts/validate_jeveration.py", "scripts/sweep_jeveration.py"]
    files += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "jeveration").glob("*.py") if p.name != "nodes.py")
    return {f: (ROOT / f).read_text(encoding="utf-8") for f in files}


INTRO = """# Jeveration → ComfyUI quantized checkpoints (Kaggle, 2× T4)

Builds the **int8 ConvRot** single-file checkpoint (and, if added to `VARIANTS`, the **W4A8 ConvRot** one) of
**[Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration)** for the **ComfyUI-Jeveration** node pack, validates
every file through the pack's own ComfyUI runtime against the fp32 reference, and publishes the files that pass
to the **public** `NidAll/Jeveration-ComfyUI` (the bf16 file and the reference are already there); every upload is visible at once.

| step | cell | what |
|---|---|---|
| setup | 1–3 | config; pinned installs + ComfyUI @ `{commit}` + the pack runtime; a quantized-layer smoke test on the GPU |
| fetch | 4 | the pinned source weights and the published `reference/` |
| bf16 baseline | 5 | validates the published bf16 file with the pack runtime (proves the runtime before any quantization) |
| build + validate + publish | 6 | per variant: build → validate → model card → upload → delete; W4A8 (off by default) retries once with its worst layers promoted to int8 |
| summary | 7 | gate table |

Gates against the fp32 reference with the same random states (plan §7): mean code KL ≤ 0.02 / 0.04 / 0.10 for bf16 / int8 /
W4A8 and decoder PSNR ≥ 40 dB on the gold codes block an upload; the dense gates are advisory. T4 is sm75: int8 runs its
native int8 matmul here, but W4A8 falls back to dequantized weights (its int8-activation kernel needs sm80+), so the W4A8
numbers here do not include activation quantization.

The int8 layout comes from the sensitivity sweep (`kaggle_sweep_jeveration.ipynb`): the vision tower stays bf16 and the
LM and image head are int8 **weight-only** (int8 storage, dequantized to bf16 for the matmul), because int8 activations
in the LM pushed image-to-image code KL to 0.085 while weight-only kept it at 0.035. W4A8 (round-to-nearest 4-bit) was
at code KL 0.79 even weight-only, so it is not built by default.

**Before you run:** Settings → Accelerator **GPU T4 ×2**, Internet **on**. Add-ons → Secrets: `HF_TOKEN` (write access).
Run all cells in order. Everything goes to `/tmp/jev` (outside the 20 GB `/kaggle/working` limit).
""".replace("{commit}", COMFY_COMMIT[:7])

CONFIG = '''# === Cell 1: configuration and preflight ===
import json, os, re, shutil, subprocess, sys
from pathlib import Path
import torch

HF_REPO_ID = "NidAll/Jeveration-ComfyUI"
HF_PRIVATE = False         # the repo is public; only applies if it has to be created
UPLOAD_TO_HF = True
# W4A8 is off: in the sweep its 4-bit weights alone put image-to-image code KL at 0.79 (gate 0.10) and text to image at
# 0.10; every LM part and every 8-layer range failed on its own. Add "w4a8_convrot" only to re-measure.
VARIANTS = ["int8_convrot"]
VALIDATE_BF16 = True          # downloads the published bf16 file (~11 GB) and checks the pack runtime against the reference
STOP_IF_BF16_FAILS = True     # a failing bf16 baseline means a runtime problem: quantized numbers would mean nothing
VALIDATE_DTYPE = "bf16"       # compute dtype of the validation (the gates were set for bf16)
AUTO_PROMOTE = 4              # W4A8: when its gate fails, rebuild once with this many more LM layers in int8
# groups left in bf16 in both variants (embed, lm, vision, head, decoder, clip_text). The vision tower stays bf16:
# with it in int8, image-to-image code KL was 0.25 (style tasks up to 0.87) and segmentation drifted 8 points, while
# text to image, which skips the vision tower, passed (KL 0.018). +0.33 GB per file.
KEEP_BF16 = ["vision"]
# groups stored int8 but multiplied in the compute dtype (ComfyUI dequantizes them; activations stay bf16). Sweep, vision
# in bf16: LM + head with int8 activations gave image-to-image code KL 0.087, weight-only 0.035 (gate 0.04). Costs the
# int8-matmul speed-up on those layers, keeps the memory saving.
WEIGHT_ONLY = ["lm", "head"]
UPLOAD_FAILED = False         # upload a variant that fails a blocking gate anyway
DELETE_AFTER_UPLOAD = True
COMFY_COMMIT = "{commit}"

WORK = Path("/tmp/jev")
IN, OUT, PACK, COMFY = WORK / "in", WORK / "out", WORK / "pack", WORK / "ComfyUI"
for d in (IN, OUT, PACK):
    d.mkdir(parents=True, exist_ok=True)

n_gpu = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(n_gpu)])
assert n_gpu >= 1, "Select a GPU accelerator (T4 x2)."
free = shutil.disk_usage(WORK).free / 1e9
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"free disk under {WORK}: {free:.0f} GB | RAM: {ram:.0f} GB")
assert free > 32, "Need ~18 GB of inputs + ~11.5 GB for the largest file (bf16 check) + headroom."
'''.replace("{commit}", COMFY_COMMIT)

INSTALL = '''# === Cell 2: pinned installs, ComfyUI at a fixed commit, the conversion script, validator and pack runtime ===
if not (COMFY / ".git").is_dir():
    subprocess.check_call(["git", "clone", "-q", "https://github.com/comfyanonymous/ComfyUI", str(COMFY)])
subprocess.check_call(["git", "-C", str(COMFY), "checkout", "-q", COMFY_COMMIT])
reqs = [l.strip() for l in (COMFY / "requirements.txt").read_text().splitlines()
        if l.strip() and not l.startswith("#") and not re.match(r"(torch|torchvision|torchaudio|comfyui-)", l.strip())]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *reqs,
                       "transformers==5.12.1", "tokenizers==0.22.2", "huggingface_hub==1.13.0", "click==8.5.1",
                       "safetensors==0.8.0", "comfy-kitchen==0.2.42"])

{embed}
for rel, src in PACK_FILES.items():
    (PACK / rel).parent.mkdir(parents=True, exist_ok=True)
    (PACK / rel).write_text(src)
print("wrote", len(PACK_FILES), "pack files:", ", ".join(PACK_FILES))
QUANTIZE, VALIDATE = PACK / "scripts" / "quantize_jeveration.py", PACK / "scripts" / "validate_jeveration.py"

def run(*args):
    cmd = [sys.executable, str(QUANTIZE), *map(str, args)]
    print("$", " ".join(cmd))
    subprocess.check_call(cmd)

def validate(path, name):
    """-> (passed, report) of one checkpoint against the reference; side-by-side PNGs under OUT/grids/<name>"""
    report = OUT / f"report_{name}.json"
    cmd = [sys.executable, str(VALIDATE), "--comfy-root", str(COMFY), "--checkpoint", str(path),
           "--reference-dir", str(REF), "--dtype", VALIDATE_DTYPE, "--out", str(report), "--png-dir", str(OUT / "grids" / name)]
    print("$", " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(COMFY))
    rep = json.loads(report.read_text()) if report.exists() else {"passed": False, "error": f"validator exit {rc}"}
    return rc == 0, rep
'''

SMOKE = '''# === Cell 3: quantized-layer smoke test on the GPU (fails fast before any long step) ===
smoke = r"""
import sys, json, importlib.util, torch
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import comfy.ops, comfy.utils, comfy.quant_ops
import comfy_kitchen as ck
spec = importlib.util.spec_from_file_location("q", sys.argv[3]); Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
dev = torch.device("cuda:0")
print("comfy_kitchen backends:", {k: v["available"] and not v["disabled"] for k, v in ck.list_backends().items()})
w, x = torch.randn(512, 1024, device=dev) * 0.05, torch.randn(8, 1024, device=dev)
for fn, tol in ((Q.quant_int8, 0.03), (Q.quant_w4a8, 0.2)):
    sd = {"lin." + k: v.cpu() for k, v in fn(w).items()}          # loaded on the CPU, then moved, as ComfyUI does
    ops = comfy.ops.mixed_precision_ops(comfy.utils.detect_layer_quantization(sd, "") or {}, torch.bfloat16)
    m = torch.nn.Module(); m.lin = ops.Linear(1024, 512, bias=False, dtype=torch.bfloat16)
    m.load_state_dict(sd, strict=False, assign=True)
    m.to(dev)
    with torch.inference_mode():
        out = m.lin(x.bfloat16()).float()
    rel = ((out - x @ w.t()).norm() / (x @ w.t()).norm()).item()
    print(fn.__name__, "relative error", round(rel, 4)); assert rel < tol, (fn.__name__, rel)
print("quantized layers OK")
"""
(WORK / "smoke.py").write_text(smoke)
subprocess.check_call([sys.executable, str(WORK / "smoke.py"), str(COMFY), str(PACK), str(QUANTIZE)], cwd=str(COMFY))
'''

FETCH = '''# === Cell 4: fetch the pinned inputs and the published reference ===
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

token = os.environ.get("HF_TOKEN")
if not token:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=token)

JEV = IN / "jeveration"; QWEN = IN / "qwen35_4b"; TAT = IN / "tatitok"; CLIP = IN / "clip336"
for f in ("jeveration.pt", "decoder512.pt", "source_decoder512.pt", "config.json", "README.md"):
    hf_hub_download("linlinlinlinsdada/Jeveration", f, revision="48c66dceebe76fbfa588072547d5360f8029ee29", local_dir=JEV)
snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", local_dir=QWEN,
                  allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "merges.txt", "vocab.json", "LICENSE"])
for f in ("model.safetensors", "config.json"):
    hf_hub_download("turkeyju/tokenizer_tatitok_bl128_vq", f, revision="7650d466a955c754265d20e57513518a4e049f00", local_dir=TAT)
hf_hub_download("timm/vit_large_patch14_clip_336.openai", "open_clip_model.safetensors",
                revision="81e38efc4637de5023b10e75a7f9bd1c6fa6b010", local_dir=CLIP)
snapshot_download(HF_REPO_ID, allow_patterns=["reference/*"], local_dir=IN / "published", token=token)
REF = IN / "published" / "reference"
assert (REF / "reference.safetensors").exists(), "the reference/ folder is missing from " + HF_REPO_ID
subprocess.check_call(["du", "-sh", str(JEV), str(QWEN), str(TAT), str(CLIP), str(REF)])
'''

BASELINE = '''# === Cell 5: bf16 baseline: the pack runtime on the published bf16 file ===
REPORTS = {}
if VALIDATE_BF16:
    bf16 = Path(hf_hub_download(HF_REPO_ID, "jeveration_bf16.safetensors", local_dir=IN / "published", token=token))
    ok, REPORTS["bf16"] = validate(bf16, "bf16")
    bf16.unlink()
    print("bf16 baseline", "PASSED" if ok else "FAILED", json.dumps(REPORTS["bf16"].get("summary"), indent=1))
    if not ok and STOP_IF_BF16_FAILS:
        raise SystemExit("the bf16 baseline failed: the runtime does not reproduce the reference, so the quantized "
                         "variants are not built. Read report_bf16.json and the grids under /tmp/jev/out/grids/bf16.")
'''

BUILD = '''# === Cell 6: build -> validate -> model card -> upload -> delete, one variant at a time ===
LAYOUT = [  # (component, int8_convrot, w4a8_convrot, group)
    ("LM MLP gate/up/down, DeltaNet qkv/z/out_proj", "int8 per-channel, ConvRot 256",
     "W4A8: int4 Lloyd-Max codes, fp8 group-16 scales, ConvRot 256; layers {int8_layers} int8", "lm"),
    ("LM full-attention q/k/v/o", "int8 ConvRot", "int8 ConvRot", "lm"),
    ("`embed_tokens`", "int8 per-row ConvRot", "int8 per-row ConvRot", "embed"),
    ("vision tower", "int8 ConvRot", "int8 ConvRot", "vision"),
    ("image-head blocks", "int8 ConvRot", "int8 ConvRot", "head"),
    ("decoder transformers", "int8 ConvRot", "int8 ConvRot", "decoder"),
    ("CLIP text linears", "int8 ConvRot", "int8 ConvRot", "clip_text"),
    ("norms, convs, biases, positional/adaLN tensors, DeltaNet a/b, logit + dense heads", "as in bf16", "as in bf16", None),
]

def layout_table(int8_layers):
    cols = [v for v in ("int8_convrot", "w4a8_convrot") if v in VARIANTS]
    lines = ["| component | " + " | ".join(f"`{v}`" for v in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for comp, i8, w4, group in LAYOUT:
        cells = []
        for v in cols:
            c = (i8 if v == "int8_convrot" else w4).replace("{int8_layers}", ", ".join(map(str, int8_layers)))
            if group in KEEP_BF16:
                c = "bf16 (kept)"
            elif group in WEIGHT_ONLY:
                c += "; weight-only (bf16 matmul)"
            cells.append(c)
        lines.append(f"| {comp} | " + " | ".join(cells) + " |")
    return chr(10).join(lines)

FILE_ROWS = {"int8_convrot": "| `jeveration_int8_convrot.safetensors` | int8 ConvRot weights (ComfyUI-native `comfy_quant`) |",
             "w4a8_convrot": "| `jeveration_w4a8_convrot.safetensors` | W4A8 ConvRot hybrid (ComfyUI-native `comfy_quant`) |"}

def card(reports, int8_layers):
    rows = []
    for name, r in reports.items():
        s, g = r.get("summary") or {}, r.get("gates") or {}
        f = lambda k, d=4: "—" if s.get(k) is None else f"{s[k]:.{d}f}"
        rows.append(f"| `{name}` | {f('t2i_kl')} | {f('t2i_top1', 3)} | {f('i2i_kl')} | {f('decoder_psnr', 1)} | "
                    f"{f('seg_miou_gap', 2)} | {f('depth_mae_m')} | {f('normal_deg', 2)} | "
                    f"{'pass' if r.get('passed') else 'FAIL'} |")
    dev = next((r for r in reports.values() if r.get("device")), {})
    device, cdtype = dev.get("device", "?"), dev.get("compute_dtype", "?")
    layout = layout_table(int8_layers)
    notes = []
    if KEEP_BF16:
        notes.append("Kept in bf16: " + ", ".join(KEEP_BF16) + " (int8 there hurt the image-conditioned tasks).")
    if WEIGHT_ONLY:
        notes.append("Weight-only groups (" + ", ".join(WEIGHT_ONLY) + ") store int8 weights that ComfyUI dequantizes "
                     "for a bf16 matmul: int8 activations there raised image-to-image code KL past the gate.")
    if notes:
        layout += chr(10) + chr(10) + " ".join(notes)
    files = chr(10).join(FILE_ROWS[v] for v in ("int8_convrot", "w4a8_convrot") if v in VARIANTS)
    tags = ", ".join(["int8"] + (["w4a8"] if "w4a8_convrot" in VARIANTS else []))
    table = chr(10).join(rows)
    return f"""---
license: apache-2.0
base_model: linlinlinlinsdada/Jeveration
pipeline_tag: text-to-image
tags: [comfyui, jeveration, text-to-image, image-to-image, depth-estimation, image-segmentation, {tags}]
---

# Jeveration for ComfyUI (native checkpoints)

Single-file checkpoints of [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration)
([paper](https://arxiv.org/abs/2611.24738), [code](https://github.com/Carol-lyh/Jeveration)) for the
ComfyUI-Jeveration node pack: text to image, image to image (soft edges, depth, colorize, anime, Ghibli, watercolor)
and dense prediction (13-class segmentation, depth, normals), each in one pass of a frozen Qwen3.5-4B with a merged
rank-256 LoRA.

## Files

| file | what |
|---|---|
| `jeveration_bf16.safetensors` | the full model in bf16 (LoRA merged in fp32 first); logit heads fp32, codebook fp16 |
{files}
| `reference/` | fp32 gold outputs of the original pipeline with the random states recorded |
| `report_*.json`, `jeveration_*.json` | validation reports; build records with each weight's relative quantization error |

Put a file in `ComfyUI/models/jeveration/` and load it with **Load Jeveration**.

## Quantization layout

{layout}

The LoRA is merged in fp32 before any rounding; quantization reads the fp32 merged weight.

## Validation (measured on Kaggle, {device}, compute {cdtype})

The pack's ComfyUI runtime on each file vs the fp32 reference, with the reference's random states: 32 text-to-image
prompts, 12 image-to-image cases, 4 dense scenes. Code KL is KL(fp32 ‖ file) per code position; PSNR is the file's
decoders on the gold codes vs the gold images; dense columns compare with the fp32 maps (no ground-truth labels).

| file | T2I code KL | T2I top-1 | I2I code KL | decoder PSNR dB | seg mIoU gap (pts) | depth MAE m | normals deg | gates |
|---|---|---|---|---|---|---|---|---|
{table}

Gates: code KL ≤ 0.02 / 0.04 / 0.10 (bf16 / int8 / W4A8) and decoder PSNR ≥ 40 dB block a file. On T4 (sm75) W4A8 runs
with dequantized weights, so its row does not include int8 activations; GPUs from sm80 use the int8-activation kernel.

## Sources and licenses

linlinlinlinsdada/Jeveration @ 48c66dc, Qwen/Qwen3.5-4B @ 851bf6e, turkeyju/tokenizer_tatitok_bl128_vq @ 7650d46,
timm/vit_large_patch14_clip_336.openai @ 81e38ef. Apache-2.0 for the Jeveration weights and code, Qwen3.5-4B and
TA-TiTok; the CLIP text tower is OpenAI's CLIP ViT-L/14-336. Please cite the Jeveration paper:

```bibtex
@article{{liu2026jeveration,
  title   = {{Jeveration: System One Models Now Generate}},
  author  = {{Liu, Yuhe and Li, Qi and Zhang, Shihua and Wang, Xinchao}},
  journal = {{arXiv preprint arXiv:2611.24738}},
  year    = {{2026}}
}}
```
"""

def upload(path, name, int8_layers):
    (OUT / "README.md").write_text(card(REPORTS, int8_layers))          # the model card first
    api.upload_file(path_or_fileobj=str(OUT / "README.md"), path_in_repo="README.md", repo_id=HF_REPO_ID)
    for extra in (OUT / f"report_{name}.json", OUT / f"jeveration_{name}.json"):
        if extra.exists():
            api.upload_file(path_or_fileobj=str(extra), path_in_repo=extra.name, repo_id=HF_REPO_ID)
    api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=HF_REPO_ID)
    print("uploaded", path.name)

api.create_repo(HF_REPO_ID, private=HF_PRIVATE, exist_ok=True)
if "bf16" in REPORTS and UPLOAD_TO_HF:
    api.upload_file(path_or_fileobj=str(OUT / "report_bf16.json"), path_in_repo="report_bf16.json", repo_id=HF_REPO_ID)
int8_layers = [0, 1, 30, 31]
for variant in VARIANTS:
    layers = list(int8_layers)
    for attempt in range(2):
        run("build", "--variants", variant, "--jeveration-dir", JEV, "--qwen-dir", QWEN, "--tatitok-dir", TAT,
            "--clip-dir", CLIP, "--out-dir", OUT, "--merge-device", "cuda:0", "--w4a8-int8-layers", ",".join(map(str, layers)),
            "--keep-bf16", ",".join(KEEP_BF16), "--weight-only", ",".join(WEIGHT_ONLY))
        path = OUT / f"jeveration_{variant}.safetensors"
        ok, REPORTS[variant] = validate(path, variant)
        print(variant, "PASSED" if ok else "FAILED", json.dumps(REPORTS[variant].get("summary"), indent=1))
        if ok or variant != "w4a8_convrot" or not AUTO_PROMOTE or attempt:
            break
        err = json.loads((OUT / f"jeveration_{variant}.json").read_text())["quant_error"]
        per_layer = {}
        for name, e in err.items():
            m = re.match(r"lm\\.model\\.layers\\.(\\d+)\\.(mlp|linear_attn)\\.", name)
            if m and int(m[1]) not in layers:
                per_layer[int(m[1])] = per_layer.get(int(m[1]), 0.0) + e
        worst = sorted(per_layer, key=per_layer.get, reverse=True)[:AUTO_PROMOTE]
        print("worst W4A8 layers by summed relative weight error:",
              [(l, round(per_layer[l], 4)) for l in sorted(per_layer, key=per_layer.get, reverse=True)[:12]])
        layers = sorted(set(layers) | set(worst))
        print("rebuilding with int8 layers", layers)
        path.unlink()
    if UPLOAD_TO_HF and (ok or UPLOAD_FAILED):
        upload(path, variant, layers)
    elif not ok:
        print(f"{variant} failed a blocking gate and was not uploaded; see {OUT / f'report_{variant}.json'}")
    if DELETE_AFTER_UPLOAD or not ok:
        path.unlink(missing_ok=True)
    if variant == "w4a8_convrot":
        int8_layers = layers
'''

SUMMARY = '''# === Cell 7: summary ===
print(f"{'file':14} {'T2I KL':>8} {'top-1':>6} {'I2I KL':>8} {'PSNR':>6} {'seg gap':>8} {'depth m':>8} {'normal':>7}  gates")
for name, r in REPORTS.items():
    s = r.get("summary") or {}
    f = lambda k, w, d: f"{s[k]:{w}.{d}f}" if s.get(k) is not None else " " * (w - 1) + "-"
    print(f"{name:14} {f('t2i_kl', 8, 4)} {f('t2i_top1', 6, 3)} {f('i2i_kl', 8, 4)} {f('decoder_psnr', 6, 1)} "
          f"{f('seg_miou_gap', 8, 2)} {f('depth_mae_m', 8, 4)} {f('normal_deg', 7, 2)}  {'pass' if r.get('passed') else 'FAIL'}")
subprocess.call(["du", "-sh", str(OUT)])
print("repo:", f"https://huggingface.co/{HF_REPO_ID}")
'''


SWEEP_INTRO = '''# Jeveration quantization sensitivity sweep (Kaggle, T4)

Finds which part of Jeveration int8 (or W4A8) quantization hurts, using the published bf16 file and fp32 reference of
the **public** `NidAll/Jeveration-ComfyUI` (no source downloads, no build, no upload, no token needed).

The bf16 file is loaded once and every eligible weight is quantized once in memory. Each configuration then quantizes
only part of the model and runs, through the pack's ComfyUI runtime, all 12 image-to-image cases, 8 text-to-image
prompts and 2 dense scenes with the reference's random states. `:w` rows dequantize the weights again (weight-only), so
comparing `x` with `x:w` separates weight error from activation error.

**Before you run:** Accelerator **GPU T4** (one is enough), Internet **on**. About 25 min per variant.
Results: the table at the end, and `/kaggle/working/sweep_<variant>.json` (download it or paste the table).
'''

SWEEP_CONFIG = '''# === Cell 1: configuration and preflight ===
import json, os, re, shutil, subprocess, sys
from pathlib import Path
import torch

HF_REPO_ID = "NidAll/Jeveration-ComfyUI"
SWEEP_VARIANTS = ["int8_convrot"]          # add "w4a8_convrot" for the W4A8 layout (on T4 its weights run dequantized)
CONFIGS = None                             # None = the script's default list; or e.g. "none,all,lm.attn,lm.attn:w"
COMFY_COMMIT = "{commit}"

WORK = Path("/tmp/jev")
IN, OUT, PACK, COMFY = WORK / "in", Path("/kaggle/working"), WORK / "pack", WORK / "ComfyUI"
for d in (IN, PACK):
    d.mkdir(parents=True, exist_ok=True)
n_gpu = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(n_gpu)])
assert n_gpu >= 1 and torch.cuda.get_device_capability(0) >= (7, 5), "Select a T4 (int8 needs sm75+)."
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
free = shutil.disk_usage(WORK).free / 1e9
print(f"free disk under {WORK}: {free:.0f} GB | RAM: {ram:.0f} GB")
assert free > 14 and ram > 24, "Needs ~12 GB of disk and ~20 GB of RAM (bf16 weights + their quantized copy)."
'''.replace("{commit}", COMFY_COMMIT)

SWEEP_FETCH = '''# === Cell 4: the published bf16 file and reference ===
from huggingface_hub import hf_hub_download, snapshot_download
token = os.environ.get("HF_TOKEN")
snapshot_download(HF_REPO_ID, allow_patterns=["reference/*"], local_dir=IN / "published", token=token)
REF = IN / "published" / "reference"
BF16 = Path(hf_hub_download(HF_REPO_ID, "jeveration_bf16.safetensors", local_dir=IN / "published", token=token))
subprocess.check_call(["du", "-sh", str(BF16), str(REF)])
'''

SWEEP_RUN = '''# === Cell 5: the sweep ===
SWEEP = PACK / "scripts" / "sweep_jeveration.py"
for variant in SWEEP_VARIANTS:
    cmd = [sys.executable, str(SWEEP), "--comfy-root", str(COMFY), "--checkpoint", str(BF16), "--reference-dir", str(REF),
           "--variant", variant, "--out", str(OUT / f"sweep_{variant}.json")] + (["--configs", CONFIGS] if CONFIGS else [])
    print("$", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(COMFY))
'''

SWEEP_SUMMARY = '''# === Cell 6: summary, worst first (paste this) ===
for variant in SWEEP_VARIANTS:
    data = json.loads((OUT / f"sweep_{variant}.json").read_text())
    print(f"\\n{variant} on {data['device']} ({data['compute_dtype']})")
    print(f"{'config':16} {'weights':>7} {'T2I KL':>8} {'I2I KL':>8} {'style':>8} {'control':>8} {'seg gap':>8} {'depth m':>8} {'normal':>7}")
    f = lambda v, d=4: "-" if v is None else f"{v:.{d}f}"
    for r in sorted(data["results"], key=lambda r: -(r["i2i_kl"] or 0)):
        print(f"{r['config']:16} {r['n_weights']:7d} {f(r['t2i_kl']):>8} {f(r['i2i_kl']):>8} {f(r['i2i_style_kl']):>8} "
              f"{f(r['i2i_control_kl']):>8} {f(r['seg_miou_gap'], 2):>8} {f(r['depth_mae_m']):>8} {f(r['normal_deg'], 2):>7}")
'''


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def main():
    embed = EMBED_MARK + json.dumps(pack_files())
    cells = [{"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
             code_cell(CONFIG), code_cell(INSTALL.replace("{embed}", embed)), code_cell(SMOKE), code_cell(FETCH),
             code_cell(BASELINE), code_cell(BUILD), code_cell(SUMMARY)]
    write(NOTEBOOK, cells)
    install = INSTALL.replace("{embed}", embed)
    write(SWEEP_NOTEBOOK, [{"cell_type": "markdown", "metadata": {}, "source": SWEEP_INTRO.splitlines(keepends=True)},
                           code_cell(SWEEP_CONFIG), code_cell(install), code_cell(SMOKE), code_cell(SWEEP_FETCH),
                           code_cell(SWEEP_RUN), code_cell(SWEEP_SUMMARY)])


def write(path, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"},
                                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", path)


def embedded_files(nb_path=NOTEBOOK):
    """-> {relative path: source} embedded in the notebook (for the byte-identity test)"""
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        for line in "".join(cell["source"]).splitlines():
            if line.startswith(EMBED_MARK):
                return json.loads(line[len(EMBED_MARK):])
    raise ValueError("no embedded pack files in the notebook")


def embedded_script(nb_path=NOTEBOOK):
    return embedded_files(nb_path)["scripts/quantize_jeveration.py"]


if __name__ == "__main__":
    main()
