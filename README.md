# Jeveration for ComfyUI

Native ComfyUI nodes for [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration)
([paper](https://arxiv.org/abs/2611.24738), [code](https://github.com/Carol-lyh/Jeveration)): a frozen Qwen3.5-4B with a
merged rank-256 LoRA that makes a whole image, or a set of dense maps, in **one backbone pass**, with no diffusion loop.

- **Text to image**: a prompt becomes 128 image codes, and a TA-TiTok decoder turns them into a 512×512 image.
- **Image to image**: soft edges (`hed`) or depth map to image, colorization, and anime / Ghibli / watercolor restyling.
- **Dense prediction**: segmentation (13 NYU room classes), metric depth and surface normals of **indoor room
  photos**. The heads were trained only on NYUv2 (4:3 landscape); other pictures give unreliable maps.

The backbone runs on ComfyUI's own Qwen3.5 layers, with ComfyUI's model management, offloading and native
`comfy_quant` int8 weights. ComfyUI core is not patched.

## Install

Requires a recent ComfyUI with V3 nodes (`comfy_api.latest`) and the native Qwen3.5 text encoder
(`comfy/text_encoders/qwen35.py`).

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/NidAll/ComfyUI-Jeveration.git
```

The pack needs `safetensors`, `tokenizers` and `numpy`, which ComfyUI already installs.

## Models

Download one checkpoint from [NidAll/Jeveration-ComfyUI](https://huggingface.co/NidAll/Jeveration-ComfyUI) and put it in
`ComfyUI/models/jeveration/` (the pack creates the folder on first start). Each file holds everything: the backbone,
the vision tower, the image heads, both decoders, the CLIP text tower and the tokenizer.

| file | what |
|---|---|
| `jeveration_int8_convrot.safetensors` | **recommended**: int8 ConvRot weights. The vision tower stays bf16; the language model and image head store int8 weights and multiply in bf16 |
| `jeveration_bf16.safetensors` | the full model in bf16 (LoRA merged in fp32 first) |

The model card lists the validation numbers of each file against the fp32 reference of the original pipeline.

## Nodes

| node | what |
|---|---|
| **Load Jeveration** | loads a checkpoint. `tasks` loads only the parts a task needs: text to image skips the vision tower, dense prediction skips the decoders |
| **Jeveration Text to Image** | prompt → image + codes |
| **Jeveration Image to Image** | image + task (+ caption for `hed` / `depth`) → image + codes |
| **Jeveration Decode Codes** | decodes codes again, optionally with a different decoder text |
| **Jeveration Dense Predict** | image → segmentation, depth and normal views, plus depth as masks (0..1 and meters) |

`seed_mode` `comfy` (the default) draws the random state on the CPU, so a seed gives the same result on every machine;
`upstream` draws on the GPU like the original pipeline.

## Example workflows

Drag one of these into ComfyUI (they also appear under the pack in the workflow templates):

- `example_workflows/01_text_to_image.json`
- `example_workflows/02_image_to_image.json`: Ghibli restyle of ComfyUI's `example.png`
- `example_workflows/03_dense_prediction.json`: load an indoor room photo in place of `example.png`
- `example_workflows/04_decode_codes_again.json`: one set of codes decoded with two texts

Each has an `_api.json` twin for the ComfyUI API.

## Building the checkpoints

`notebooks/kaggle_quantize_jeveration.ipynb` (Kaggle, 2× T4) builds the quantized file from the original weights,
validates it with this pack's runtime against the fp32 reference (code KL and decoder PSNR gates) and uploads only files
that pass. `notebooks/kaggle_sweep_jeveration.ipynb` measures which parts of the model quantization hurts. The scripts
behind them are in `scripts/`; `tools/` regenerates the notebooks and the example workflows.

W4A8 is implemented but not published: with round-to-nearest 4-bit weights the image-to-image results drifted far past
the gate.

## Tests

```sh
cd ComfyUI/custom_nodes/ComfyUI-Jeveration
../../venv/bin/python -m unittest discover -s tests -v
```

They use tiny random models and the real checkpoint's header only; no weights are downloaded.

## License and credits

Apache-2.0 (see `LICENSE` and `NOTICE`). Jeveration is by Yuhe Liu, Qi Li, Shihua Zhang and Xinchao Wang; the
TA-TiTok decoder is ByteDance's (Apache-2.0); the CLIP text tower is OpenAI's CLIP ViT-L/14-336. Please cite the paper:

```bibtex
@article{liu2026jeveration,
  title   = {Jeveration: System One Models Now Generate},
  author  = {Liu, Yuhe and Li, Qi and Zhang, Shihua and Wang, Xinchao},
  journal = {arXiv preprint arXiv:2611.24738},
  year    = {2026}
}
```
