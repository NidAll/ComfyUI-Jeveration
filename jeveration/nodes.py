"""ComfyUI V3 nodes for Jeveration: load, text to image, image to image, dense prediction, decode codes."""
import logging

import torch

import comfy.model_management as mm
import comfy.utils
from comfy_api.latest import io

from . import config as C
from . import loader
from . import pipeline as P

Jeveration = io.Custom("JEVERATION")
JevCodes = io.Custom("JEV_CODES")

# which roots each task needs
_TASK_ROOTS = {"all": ("core", "vision", "codec"), "text_to_image": ("core", "codec"),
               "text_and_image_to_image": ("core", "vision", "codec"), "dense_prediction": ("core", "vision")}
_DTYPES = {"auto": None, "bfloat16": torch.bfloat16, "float16": torch.float16}


def _require(model, *roots):
    missing = [r for r in roots if getattr(model, r) is None]
    if missing:
        raise ValueError(f"this Jeveration model was loaded without {', '.join(missing)}; set the loader's tasks to "
                         f"'all' or to one that includes this node")


def _sampling_inputs():
    return [
        io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
        io.Int.Input("batch_size", default=1, min=1, max=16, tooltip="images per prompt or per source image"),
        io.Combo.Input("seed_mode", options=["comfy", "upstream"], default="comfy", advanced=True,
                       tooltip="comfy: random draws on the CPU, the same on every machine. upstream: draws on the GPU like "
                               "the reference pipeline."),
        io.Float.Input("temperature", default=1.0, min=0.05, max=2.0, step=0.05, advanced=True,
                       tooltip="code sampling temperature; 1.0 is the trained setting"),
        io.Int.Input("top_k", default=0, min=0, max=C.CODEBOOK_SIZE, advanced=True, tooltip="0 = no top-k cut"),
    ]


class JeverationLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JeverationLoader",
            display_name="Load Jeveration",
            category="loaders/jeveration",
            description="Load a comfy-jeveration-v1 checkpoint (bf16, int8 ConvRot or W4A8 ConvRot) from models/jeveration.",
            inputs=[
                io.Combo.Input("model_name", options=loader.list_models(),
                               tooltip="a converted .safetensors in models/jeveration/"),
                io.Combo.Input("tasks", options=list(_TASK_ROOTS), default="all",
                               tooltip="load only the parts the chosen tasks need (dense prediction skips the decoders, "
                                       "text to image skips the vision tower)"),
                io.Combo.Input("compute_dtype", options=list(_DTYPES), default="auto", advanced=True,
                               tooltip="auto: bf16 where supported, else fp16"),
            ],
            outputs=[Jeveration.Output(display_name="jeveration")],
        )

    @classmethod
    def execute(cls, model_name, tasks="all", compute_dtype="auto"):
        model = loader.load_jeveration(loader.resolve_model_path(model_name), dtype=_DTYPES[compute_dtype],
                                       components=_TASK_ROOTS[tasks])
        return io.NodeOutput(model)


class JeverationTextToImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JeverationTextToImage",
            display_name="Jeveration Text to Image",
            category="jeveration",
            description="One backbone pass from a prompt to 128 image codes, then the TA-TiTok decoder to a 512x512 image.",
            inputs=[Jeveration.Input("jeveration"),
                    io.String.Input("prompt", multiline=True, default="a red fox in fresh snow, golden hour"),
                    *_sampling_inputs()],
            outputs=[io.Image.Output(display_name="image"), JevCodes.Output(display_name="codes")],
        )

    @classmethod
    def execute(cls, jeveration, prompt, seed, batch_size, seed_mode="comfy", temperature=1.0, top_k=0):
        model = jeveration
        _require(model, "core", "codec")
        pbar = comfy.utils.ProgressBar(2)
        gen = P.make_generator(seed, seed_mode, model.load_device)
        codes, _, _, _ = P.text_to_image_codes(model, prompt, batch_size, gen, temperature, top_k)
        pbar.update(1)
        mm.throw_exception_if_processing_interrupted()
        texts = [prompt] * batch_size
        image = P.decode(model, codes, texts)
        pbar.update(1)
        return io.NodeOutput(image, {"codes": codes.cpu(), "texts": texts, "source": None, "task_ids": None})


class JeverationImageToImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JeverationImageToImage",
            display_name="Jeveration Image to Image",
            category="jeveration",
            description="Control-to-image (soft edges, depth), colorization and style transfer (anime, Ghibli, watercolor). "
                        "Each source is resized (shorter side) and centre-cropped to 512x512.",
            inputs=[Jeveration.Input("jeveration"),
                    io.Image.Input("image", tooltip="the edge map, depth map, grayscale photo or photo to restyle"),
                    io.Combo.Input("task", options=list(C.I2I_TASKS), default="hed"),
                    io.String.Input("caption", multiline=True, default="",
                                    tooltip="what the picture shows; read by the edge and depth tasks only"),
                    io.Int.Input("wording", default=0, min=0, max=2, advanced=True,
                                 tooltip="which of the three trained instruction wordings to use (edge, depth, colorize)"),
                    *_sampling_inputs()],
            outputs=[io.Image.Output(display_name="image"), JevCodes.Output(display_name="codes")],
        )

    @classmethod
    def execute(cls, jeveration, image, task, caption, seed, batch_size, wording=0, seed_mode="comfy", temperature=1.0,
                top_k=0):
        model = jeveration
        _require(model, "core", "vision", "codec")
        instruction, dec_text = P.i2i_texts(model.settings, task, caption.strip(), wording)
        task_id = model.settings["decoder_task_id"][task]
        n = image.shape[0]
        pbar = comfy.utils.ProgressBar(2 * n)
        images, all_codes, sources = [], [], []
        for i in range(n):
            src = P.to_uint8_square(image[i])
            gen = P.make_generator(seed + i, seed_mode, model.load_device)
            codes, _, _, _ = P.image_to_image_codes(model, src, instruction, batch_size, gen, temperature, top_k)
            pbar.update(1)
            mm.throw_exception_if_processing_interrupted()
            batch_src = src[None].expand(batch_size, -1, -1, -1)
            images.append(P.decode(model, codes, [dec_text] * batch_size, batch_src, [task_id] * batch_size))
            all_codes.append(codes.cpu())
            sources.append(batch_src)
            pbar.update(1)
        b = n * batch_size
        out = {"codes": torch.cat(all_codes), "texts": [dec_text] * b, "source": torch.cat(sources),
               "task_ids": [task_id] * b}
        return io.NodeOutput(torch.cat(images), out)


class JeverationDecodeCodes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JeverationDecodeCodes",
            display_name="Jeveration Decode Codes",
            category="jeveration",
            description="Decode Jeveration image codes again, optionally with a different decoder text.",
            inputs=[Jeveration.Input("jeveration"), JevCodes.Input("codes"),
                    io.String.Input("text_override", multiline=True, default="",
                                    tooltip="empty: the text the codes were made with")],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    def execute(cls, jeveration, codes, text_override=""):
        _require(jeveration, "core", "codec")
        texts = [text_override.strip()] * len(codes["texts"]) if text_override.strip() else codes["texts"]
        return io.NodeOutput(P.decode(jeveration, codes["codes"], texts, codes["source"], codes["task_ids"]))


class JeverationDensePredict(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JeverationDensePredict",
            display_name="Jeveration Dense Predict",
            category="jeveration",
            description="Segmentation (13 NYU room classes), metric depth and surface normals at the input size. Trained "
                        "only on NYUv2 indoor room photos (4:3 landscape): portraits, illustrations and outdoor pictures "
                        "give unreliable maps. Like upstream, the input is resized to 768x576, so other aspect ratios "
                        "are stretched. The vision tower and the shared prompt prefix run once for all chosen tasks.",
            inputs=[Jeveration.Input("jeveration"),
                    io.Image.Input("image", tooltip="a photo of an indoor room, ideally 4:3 landscape (e.g. 640x480)"),
                    io.Boolean.Input("segmentation", default=True),
                    io.Boolean.Input("depth", default=True),
                    io.Boolean.Input("normals", default=True),
                    io.Float.Input("seg_overlay", default=0.15, min=0.0, max=1.0, step=0.05, advanced=True,
                                   tooltip="share of the picture blended into the segmentation view")],
            outputs=[io.Image.Output(display_name="segmentation"), io.Image.Output(display_name="depth"),
                     io.Image.Output(display_name="normals"),
                     io.Mask.Output(display_name="depth_mask", tooltip="depth scaled to 0..1 per image, near = 1"),
                     io.Mask.Output(display_name="depth_meters", tooltip="predicted depth in meters")],
        )

    @classmethod
    def execute(cls, jeveration, image, segmentation=True, depth=True, normals=True, seg_overlay=0.15):
        model = jeveration
        _require(model, "core", "vision")
        tasks = [t for t, on in zip(C.DENSE_TASKS, (segmentation, depth, normals)) if on]
        if not tasks:
            raise ValueError("choose at least one of segmentation, depth or normals")
        n, h, w = image.shape[:3]
        hh, ww = C.DENSE_INPUT_HW
        if abs((w / h) / (ww / hh) - 1) > 0.15:
            logging.warning(f"Jeveration Dense Predict: the input is {w}x{h}; the model was trained on {ww}x{hh} (4:3 "
                            f"landscape) indoor photos, so this picture is stretched and the maps are less reliable")
        blank = torch.zeros(n, h, w, 3)
        seg_v, depth_v, norm_v = blank.clone(), blank.clone(), blank.clone()
        mask, meters = torch.zeros(n, h, w), torch.zeros(n, h, w)
        pbar = comfy.utils.ProgressBar(n)
        for i in range(n):
            pic = image[i].clamp(0, 1).mul(255).round().to(torch.uint8)
            raw = P.dense_predict(model, pic, tasks)
            if "seg" in raw:
                seg = P.to_predictions("seg", raw["seg"])[0]
                v = P.seg_view(seg)
                seg_v[i] = (1 - seg_overlay) * v + seg_overlay * image[i, ..., :3].cpu().float()
            if "depth" in raw:
                d = P.to_predictions("depth", raw["depth"])[0]
                depth_v[i] = P.depth_view(d)
                meters[i] = d
                lo, hi = torch.quantile(d.flatten(), 0.02), torch.quantile(d.flatten(), 0.98)
                mask[i] = 1 - ((d - lo) / (hi - lo).clamp_min(1e-3)).clamp(0, 1)
            if "normal" in raw:
                norm_v[i] = P.normal_view(P.to_predictions("normal", raw["normal"])[0])
            pbar.update(1)
            mm.throw_exception_if_processing_interrupted()
        return io.NodeOutput(seg_v, depth_v, norm_v, mask, meters)


NODES = [JeverationLoader, JeverationTextToImage, JeverationImageToImage, JeverationDecodeCodes, JeverationDensePredict]
