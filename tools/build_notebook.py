#!/usr/bin/env python3
"""Write notebooks/kaggle_quantize_jeveration.ipynb with scripts/quantize_jeveration.py embedded byte-identically.

Run after every change to the script:  python tools/build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "quantize_jeveration.py"
NOTEBOOK = ROOT / "notebooks" / "kaggle_quantize_jeveration.ipynb"
EMBED_MARK = "QUANTIZE_SOURCE = "

INTRO = """# Jeveration → ComfyUI checkpoints (Kaggle, 2× T4)

Builds the ComfyUI-native single-file checkpoint of **[Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration)**
for the **ComfyUI-Jeveration** node pack, records an fp32 reference, and publishes both **privately** to Hugging Face.

| step | cell | output |
|---|---|---|
| inspect | 4 | `inventory.json`: every tensor of the three `.pt` files, checked against the architecture; sha256 of the downloads |
| reference | 5 | `reference.safetensors` + PNGs: fp32 gold logits, codes and images (32 text-to-image, 12 image-to-image, 4 dense) with recorded random states |
| build | 6 | `jeveration_bf16.safetensors` (~11.7 GB): Qwen3.5-4B with the LoRA merged in fp32, heads, decoders, CLIP text, tokenizer |
| publish | 7 | model card first, then the files; each built checkpoint is deleted after upload |

int8 ConvRot and W4A8 ConvRot builds come in a later version of this notebook.

**Before you run:** Settings → Accelerator **GPU T4 ×2**, Internet **on**. Add-ons → Secrets: `HF_TOKEN` (write access).
Run all cells in order. Inputs go to `/tmp/jev` (outside the 20 GB `/kaggle/working` limit).
"""

CONFIG = '''# === Cell 1: configuration and preflight ===
import os, shutil, subprocess, sys
from pathlib import Path
import torch

HF_REPO_ID = "NidAll/Jeveration-ComfyUI"
HF_PRIVATE = True
UPLOAD_TO_HF = True
RUN_INSPECT = True
RUN_REFERENCE = True
BUILD_BF16 = True
DELETE_AFTER_UPLOAD = True

WORK = Path("/tmp/jev")
IN = WORK / "in"
OUT = WORK / "out"
SCRIPTS = WORK / "scripts"
for d in (IN, OUT, SCRIPTS):
    d.mkdir(parents=True, exist_ok=True)

n_gpu = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(n_gpu)])
assert n_gpu >= 2, "Select the GPU T4 x2 accelerator: the fp32 reference needs two 16 GB GPUs."
DEVICES = "cuda:0,cuda:1"
free = shutil.disk_usage(WORK).free / 1e9
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"free disk under {WORK}: {free:.0f} GB | RAM: {ram:.0f} GB")
assert free > 35, "Need ~18 GB of inputs + ~12 GB for the bf16 file + headroom."
'''

INSTALL = '''# === Cell 2: install pinned dependencies and write the conversion script ===
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "transformers==5.12.1", "tokenizers==0.22.2", "huggingface_hub==1.13.0", "click==8.5.1",
                       "safetensors==0.8.0", "open_clip_torch==3.3.0", "omegaconf==2.3.0", "einops==0.8.1"])
# flash-linear-attention is deliberately not installed: its Triton kernels need sm80; T4 uses the torch path.

QUANTIZE_SCRIPT = SCRIPTS / "quantize_jeveration.py"
{embed}
QUANTIZE_SCRIPT.write_text(QUANTIZE_SOURCE)
print("wrote", QUANTIZE_SCRIPT, len(QUANTIZE_SOURCE), "bytes")

def run(*args):
    cmd = [sys.executable, str(QUANTIZE_SCRIPT), *map(str, args)]
    print("$", " ".join(cmd))
    subprocess.check_call(cmd)
'''

FETCH = '''# === Cell 3: fetch the pinned inputs ===
from huggingface_hub import hf_hub_download, snapshot_download

JEV = IN / "jeveration"; QWEN = IN / "qwen35_4b"; TAT = IN / "tatitok"; CLIP = IN / "clip336"; CODE = IN / "code"
for f in ("jeveration.pt", "decoder512.pt", "source_decoder512.pt", "config.json", "README.md"):
    hf_hub_download("linlinlinlinsdada/Jeveration", f, revision="48c66dceebe76fbfa588072547d5360f8029ee29", local_dir=JEV)
snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", local_dir=QWEN,
                  allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "merges.txt", "vocab.json", "LICENSE"])
for f in ("model.safetensors", "config.json"):
    hf_hub_download("turkeyju/tokenizer_tatitok_bl128_vq", f, revision="7650d466a955c754265d20e57513518a4e049f00", local_dir=TAT)
hf_hub_download("timm/vit_large_patch14_clip_336.openai", "open_clip_model.safetensors",
                revision="81e38efc4637de5023b10e75a7f9bd1c6fa6b010", local_dir=CLIP)
if not (CODE / ".git").is_dir():
    subprocess.check_call(["git", "clone", "-q", "https://github.com/Carol-lyh/Jeveration", str(CODE)])
subprocess.check_call(["git", "-C", str(CODE), "checkout", "-q", "cf74be36efe522bdf49adc3326fe233190731812"])
subprocess.check_call(["du", "-sh", str(JEV), str(QWEN), str(TAT), str(CLIP)])
'''

INSPECT = '''# === Cell 4: inspect the weights ===
import json
if RUN_INSPECT:
    run("inspect", "--jeveration-dir", JEV, "--qwen-dir", QWEN, "--clip-dir", CLIP, "--out-dir", OUT, "--verify-sha")
    inv = json.loads((OUT / "inventory.json").read_text())
    print("LoRA params:", inv["jeveration"]["lora_params"], "| decoder trunk shared:", inv["source_decoder_shares_trunk"])
'''

REFERENCE = '''# === Cell 5: fp32 reference (gold outputs with recorded random states) ===
if RUN_REFERENCE:
    run("reference", "--jeveration-dir", JEV, "--qwen-dir", QWEN, "--tatitok-dir", TAT, "--clip-dir", CLIP,
        "--code-dir", CODE, "--devices", DEVICES, "--out-dir", OUT / "reference")
    from IPython.display import Image as _Img, display
    for p in sorted((OUT / "reference" / "png").glob("*.png"))[:6]:
        display(_Img(filename=str(p), width=256))
'''

BUILD = '''# === Cell 6: build the bf16 checkpoint ===
if BUILD_BF16:
    run("build", "--variants", "bf16", "--jeveration-dir", JEV, "--qwen-dir", QWEN, "--tatitok-dir", TAT,
        "--clip-dir", CLIP, "--out-dir", OUT, "--merge-device", "cuda:0")
    print((OUT / "jeveration_bf16.json").read_text())
'''

PUBLISH = '''# === Cell 7: model card, then private upload ===
import json
from huggingface_hub import HfApi

CARD = """---
license: apache-2.0
base_model: linlinlinlinsdada/Jeveration
pipeline_tag: text-to-image
tags: [comfyui, jeveration, text-to-image, image-to-image, depth-estimation, image-segmentation]
---

# Jeveration for ComfyUI (native checkpoints)

Single-file checkpoints of [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration)
([paper](https://arxiv.org/abs/2611.24738), [code](https://github.com/Carol-lyh/Jeveration)) for the
ComfyUI-Jeveration node pack. Jeveration returns a 512 x 512 image, an image-to-image result or dense maps in one pass
of a frozen Qwen3.5-4B with a rank-256 LoRA.

## Files

| file | what |
|---|---|
| `jeveration_bf16.safetensors` | Qwen3.5-4B (language model + vision tower) with the LoRA merged in fp32, then bf16; image head, dense heads, TA-TiTok 512-px decoders, CLIP ViT-L/14-336 text tower, Qwen tokenizer. Logit-producing heads stay fp32, the codebook fp16. |
| `reference/` | fp32 gold outputs of the original pipeline (logits, codes, images, dense maps) with the random states recorded, used by the node pack's parity tests |
| `inventory.json` | every tensor of the released `.pt` files |

Schema `comfy-jeveration-v1`: `lm.model.*` / `lm.visual.*` (ComfyUI Qwen3.5 names), `jev.*` (Jeveration heads),
`decoder.*`, `source_decoder.*`, `clip_text.*`, `tokenizer.qwen_json`; build settings are in the safetensors metadata.

## Method

- LoRA merged as `W + B @ A` in fp32 (alpha = rank, scale 1), then rounded once. `lm_head` and the MTP layer are dropped.
- Sources: linlinlinlinsdada/Jeveration @ 48c66dc, Qwen/Qwen3.5-4B @ 851bf6e,
  turkeyju/tokenizer_tatitok_bl128_vq @ 7650d46, timm/vit_large_patch14_clip_336.openai @ 81e38ef.
- int8 ConvRot and W4A8 ConvRot variants will follow, with measured code-KL gates against the fp32 reference.

## Licenses

Apache-2.0 for the Jeveration weights and code, Qwen3.5-4B and TA-TiTok. The CLIP text tower is OpenAI's CLIP
ViT-L/14-336. Please cite the Jeveration paper:

```bibtex
@article{liu2026jeveration,
  title   = {Jeveration: System One Models Now Generate},
  author  = {Liu, Yuhe and Li, Qi and Zhang, Shihua and Wang, Xinchao},
  journal = {arXiv preprint arXiv:2611.24738},
  year    = {2026}
}
```
"""

if UPLOAD_TO_HF:
    token = os.environ.get("HF_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(HF_REPO_ID, private=HF_PRIVATE, exist_ok=True)
    (OUT / "README.md").write_text(CARD)
    api.upload_file(path_or_fileobj=str(OUT / "README.md"), path_in_repo="README.md", repo_id=HF_REPO_ID)
    if (OUT / "inventory.json").exists():
        api.upload_file(path_or_fileobj=str(OUT / "inventory.json"), path_in_repo="inventory.json", repo_id=HF_REPO_ID)
    if (OUT / "reference" / "reference.safetensors").exists():
        api.upload_folder(folder_path=str(OUT / "reference"), path_in_repo="reference", repo_id=HF_REPO_ID)
    ck = OUT / "jeveration_bf16.safetensors"
    if ck.exists():
        api.upload_file(path_or_fileobj=str(ck), path_in_repo=ck.name, repo_id=HF_REPO_ID)
        api.upload_file(path_or_fileobj=str(OUT / "jeveration_bf16.json"), path_in_repo="jeveration_bf16.json",
                        repo_id=HF_REPO_ID)
        if DELETE_AFTER_UPLOAD:
            ck.unlink()
            print("uploaded and deleted", ck.name)
    print("done:", f"https://huggingface.co/{HF_REPO_ID}")
'''

SUMMARY = '''# === Cell 8: summary ===
subprocess.call(["du", "-sh", str(OUT)])
for p in sorted(OUT.rglob("*.json")):
    print(p.relative_to(OUT))
'''


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def main():
    script = SCRIPT.read_text(encoding="utf-8")
    embed = EMBED_MARK + json.dumps(script)
    cells = [{"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
             code_cell(CONFIG), code_cell(INSTALL.replace("{embed}", embed)), code_cell(FETCH), code_cell(INSPECT),
             code_cell(REFERENCE), code_cell(BUILD), code_cell(PUBLISH), code_cell(SUMMARY)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"},
                                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", NOTEBOOK)


def embedded_script(nb_path=NOTEBOOK):
    """-> the script text embedded in the notebook (for the byte-identity test)"""
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        for line in "".join(cell["source"]).splitlines():
            if line.startswith(EMBED_MARK):
                return json.loads(line[len(EMBED_MARK):])
    raise ValueError("no embedded script in the notebook")


if __name__ == "__main__":
    main()
