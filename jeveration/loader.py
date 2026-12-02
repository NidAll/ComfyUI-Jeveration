"""Single-file loader: one `comfy-jeveration-v1` safetensors -> three ComfyUI-managed roots.

    core    `lm.model.*` (native Qwen35Transformer) + `jev.*` (decision inputs, image head, code and dense heads)
    vision  `lm.visual.*` (native Qwen3.5 vision tower)          image-to-image and dense prediction only
    codec   `clip_text.*` + `decoder.*` + `source_decoder.*`      text-to-image and image-to-image only

Each root has its own `CoreModelPatcher` and is made resident only through `JeverationModel.load_*` with
`comfy.model_management.load_models_gpu` and an estimate of the memory its pass needs; ComfyUI evicts or streams it
(lowvram, dynamic VRAM) when room is short. Quantized layers (`comfy_quant`: int8 ConvRot, W4A8 ConvRot) load through
`comfy.ops.mixed_precision_ops`, the same path as ComfyUI's own quantized checkpoints.
"""
import json
import os

import torch
import torch.nn as nn
from safetensors import safe_open
from tokenizers import Tokenizer

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths
from comfy.text_encoders.qwen35 import QWEN35_VISION_DEFAULTS, Qwen35Transformer, Qwen35VisionModel, _make_config

from . import config as C
from .decoder import Codec
from .heads import JeverationHeads


def register_model_folder():
    path = os.path.join(folder_paths.models_dir, C.MODEL_FOLDER)
    os.makedirs(path, exist_ok=True)
    if C.MODEL_FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.add_model_folder_path(C.MODEL_FOLDER, path)
    folder_paths.folder_names_and_paths[C.MODEL_FOLDER][1].update({".safetensors"})


def list_models():
    register_model_folder()
    return sorted(folder_paths.get_filename_list(C.MODEL_FOLDER))


def resolve_model_path(name):
    register_model_folder()
    return folder_paths.get_full_path_or_raise(C.MODEL_FOLDER, name)


class CoreRoot(nn.Module):
    def __init__(self, text_config, ops, dtype, device):
        super().__init__()
        self.lm = nn.Module()
        self.lm.model = Qwen35Transformer(text_config, device=device, dtype=dtype, ops=ops)
        self.jev = JeverationHeads(text_config.hidden_size, ops, dtype, device)


class VisionRoot(nn.Module):
    def __init__(self, vision_config, ops, dtype, device):
        super().__init__()
        self.lm = nn.Module()
        self.lm.visual = Qwen35VisionModel(vision_config, device=device, dtype=dtype, ops=ops)


ROOT_PREFIXES = {"core": ("lm.model.", "jev."), "vision": ("lm.visual.",),
                 "codec": ("clip_text.", "decoder.", "source_decoder.")}
_IGNORED_MISSING = ("clip_text.text_projection.weight",)


class JeverationModel:
    """handle passed between nodes: the three roots, their patchers, tokenizers and the checkpoint's settings"""

    def __init__(self, roots, patchers, tokenizer, prompt_ids, settings, dtype, variant, name):
        self.core, self.vision, self.codec = roots
        self.core_patcher, self.vision_patcher, self.codec_patcher = patchers
        self.tokenizer, self.prompt_ids, self.settings = tokenizer, prompt_ids, settings
        self.dtype, self.variant, self.name = dtype, variant, name
        self._clip_tokenizer = None

    @property
    def load_device(self):
        return self.core_patcher.load_device

    def _load(self, patcher, memory):
        mm.load_models_gpu([patcher], memory_required=int(memory))
        return patcher.load_device

    def load_core(self, tokens):
        """the backbone + heads, with room for `tokens` positions of activations and attention state"""
        h = self.core.lm.model.config.hidden_size
        return self._load(self.core_patcher, tokens * h * 64 * mm.dtype_size(self.dtype) + (256 << 20))

    def load_vision(self, patches):
        return self._load(self.vision_patcher, patches * 1024 * 48 * mm.dtype_size(self.dtype) + (128 << 20))

    def load_codec(self, batch):
        return self._load(self.codec_patcher, batch * 1230 * 1024 * 40 * mm.dtype_size(self.dtype) + (128 << 20))

    def clip_tokenizer(self):
        if self._clip_tokenizer is None:
            from transformers import CLIPTokenizer
            import comfy.sd1_clip
            path = os.path.join(os.path.dirname(os.path.realpath(comfy.sd1_clip.__file__)), "sd1_tokenizer")
            self._clip_tokenizer = CLIPTokenizer.from_pretrained(path)
        return self._clip_tokenizer


def build_ops(state_dict, dtype):
    quant = comfy.utils.detect_layer_quantization(state_dict, "")
    return comfy.ops.mixed_precision_ops(quant or {}, dtype)


def load_jeveration(path, dtype=None, components=("core", "vision", "codec"), device=None, offload_device=None,
                    state_dict=None):
    """load a comfy-jeveration-v1 file -> JeverationModel. components: the roots to materialise (a missing root is
    None and its tasks are unavailable). state_dict: tensors to use instead of the file's (metadata still comes from
    `path`; the dict is consumed), e.g. a partly quantized copy for a sensitivity sweep."""
    with safe_open(path, framework="pt", device="cpu") as f:
        md = f.metadata() or {}
    if md.get("format") != C.FORMAT:
        raise ValueError(f"{os.path.basename(path)} is not a {C.FORMAT} checkpoint (format={md.get('format')!r}); "
                         f"convert it with scripts/quantize_jeveration.py")
    cfg = json.loads(md["config"])
    settings = cfg["jeveration"]
    prompt_ids = json.loads(md["prompt_ids"])
    shared = md.get("source_decoder_shares_trunk") == "true"
    variant = md.get("variant", "bf16")

    load_device = device or mm.get_torch_device()
    offload_device = offload_device or mm.unet_offload_device()
    if dtype is None:
        dtype = torch.bfloat16 if mm.should_use_bf16(load_device) else torch.float16

    sd = state_dict if state_dict is not None else comfy.utils.load_torch_file(path, safe_load=True)
    tok = Tokenizer.from_str(sd.pop("tokenizer.qwen_json").numpy().tobytes().decode("utf-8"))
    ops = build_ops(sd, dtype)

    tc = cfg.get("text_config", {})
    text_config = _make_config(cfg.get("qwen35_model_type", "qwen35_4b"), {})
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "linear_num_value_heads"):
        if key in tc:
            assert getattr(text_config, key) == tc[key], f"{key}: checkpoint {tc[key]}, native config {getattr(text_config, key)}"
    vision_config = {**QWEN35_VISION_DEFAULTS, "out_hidden_size": text_config.hidden_size}

    builders = {"core": lambda: CoreRoot(text_config, ops, dtype, offload_device),
                "vision": lambda: VisionRoot(vision_config, ops, dtype, offload_device),
                "codec": lambda: Codec(ops, dtype, offload_device, shared)}
    roots, patchers = [], []
    for name in ("core", "vision", "codec"):
        part = {k: sd.pop(k) for k in [k for k in sd if k.startswith(ROOT_PREFIXES[name])]}
        if name not in components:
            roots.append(None)
            patchers.append(None)
            continue
        root = builders[name]()
        missing, unexpected = root.load_state_dict(part, strict=False, assign=True)
        missing = [k for k in missing if not k.endswith(".comfy_quant") and k not in _IGNORED_MISSING]
        if missing or unexpected:
            raise RuntimeError(f"{name}: {len(missing)} missing (e.g. {missing[:4]}), {len(unexpected)} unexpected "
                               f"(e.g. {unexpected[:4]})")
        root.eval().requires_grad_(False)
        roots.append(root)
        patchers.append(comfy.model_patcher.CoreModelPatcher(root, load_device=load_device, offload_device=offload_device))
    leftover = [k for k in sd if not k.startswith(sum(ROOT_PREFIXES.values(), ()))]
    if leftover:
        raise RuntimeError(f"unrecognised tensors in the checkpoint: {leftover[:5]}")
    return JeverationModel(roots, patchers, tok, prompt_ids, settings, dtype, variant, os.path.basename(path))
