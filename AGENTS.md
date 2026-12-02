# Native Jeveration owner

Native ComfyUI pack for Jeveration (frozen Qwen3.5-4B + rank-256 LoRA that returns a 512² image, an image-to-image result
or dense maps in one backbone pass) and its Kaggle conversion notebook. Plan and evidence: `docs/PLAN.md` (local only, not tracked).

Keep the runtime, nodes, conversion script, notebook and tests in this package. Do not edit ComfyUI core and do not
monkey-patch `comfy.model_detection` or `comfy.supported_models`. Import the native `comfy.text_encoders.qwen35` layers
instead of copying them.

## Status

- Phase 1 (conversion, reference, bf16 build) is done; the bf16 file and the fp32 reference are on HF.
- Runtime and V3 nodes pass the Kaggle gates on the real bf16 and int8_convrot files (both on HF); never run in a
  local ComfyUI (no weights here). int8 = vision bf16, LM + head weight-only (T4 sweep); W4A8 RTN failed, off.

## Layout

- `jeveration/`: `backbone.py` is the two-pass forward on native Qwen35 layers: a causal prefix (cached K/V and
  DeltaNet state), then a maskless bidirectional decision step of more than 8 rows (native decode takes ≤8).
  `heads.py` holds the `jev.*` modules. `decoder.py` holds TA-TiTok, the source decoder and the native CLIP text tower.
  `loader.py` splits one file into core / vision / codec roots, each with its own CoreModelPatcher.
  The others are `pipeline.py`, `nodes.py` and `config.py`.
- `scripts/quantize_jeveration.py` (inspect, reference, build), `scripts/validate_jeveration.py` (the runtime on a
  checkpoint vs `reference.safetensors` → report + gates), `scripts/sweep_jeveration.py` (quantize parts of the bf16
  file in memory → per-part code KL; notebook `kaggle_sweep_jeveration.ipynb`), `tools/build_notebook.py` (writes both
  notebooks, embedding the scripts and `jeveration/*.py` except `nodes.py`), `tools/build_workflows.py` (writes
  `example_workflows/` UI + API from the node schemas; a test checks them with ComfyUI's prompt validator).

## Checkpoint schema (`comfy-jeveration-v1`, one safetensors file)

- `lm.model.*` / `lm.visual.*`: native ComfyUI Qwen3.5-4B names (HF `model.language_model.` → `model.`,
  `model.visual.` → `visual.`). The LoRA is merged in fp32 (`W + B @ A`, scale 1). `lm_head` and `mtp.*` are dropped.
- `jev.*`: the upstream non-LM parameters under their upstream names (`z_in`, `z_pos`, `mask_emb`, `t_mlp`, `h_mlp`,
  `cond`, `head.*`, `code_head`, `code_wide`, `dense_*`), plus `jev.lat_mean`, `jev.lat_std` and `jev.codebook` (fp16).
  Sinusoids keep the upstream `[sin, cos]` order.
- `decoder.*` / `source_decoder.*`: TA-TiTok names, except `attn.in_proj_weight|bias` → `attn.in_proj.weight|bias` and
  `ffn.0.*` → `ffn.conv.*`. If the two decoder trunks are byte-identical, `source_decoder.*` holds only `cond_*` keys and
  metadata `source_decoder_shares_trunk` is `"true"`.
- `clip_text.*`: OpenAI CLIP ViT-L/14-336 text tower in HF `CLIPTextModel` names (`text_model.*`). Projection and logit
  scale are dropped. open_clip pads with token id 0, and the decoder reads all 77 positions.
- `tokenizer.qwen_json`: the Qwen3.5 `tokenizer.json` as a uint8 tensor. `__metadata__` holds `format`, `variant`,
  `config` (JSON), `prompt_ids` (JSON: chat-template head/tail/mid ids and pad id) and `quant_layout` (JSON).
- Precision (bf16 variant): fp32 for `jev.code_head`, `jev.code_wide`, `jev.z_in`, `jev.z_pos`, `jev.mask_emb`,
  `jev.dense_*`, `jev.lat_*`; fp16 for `jev.codebook`; bf16 for everything else.
- Quantized variants replace a weight by native `comfy_quant` fields, ConvRot group 256:
  - int8: `weight` int8 [N,K], `weight_scale` f32 [N,1], format `int8_tensorwise`. The embedding is per row.
  - W4A8: `weight` int8 [N,K/2] (packed codes), `weight_s_rel` f8_e4m3 [N,K/16], `weight_s_channel` f32 [N],
    `weight_codebook` f32 [16], format `asym_w4a8_int8`.
  - Which weights get which format: `quant_kind` in the script. W4A8 is applied only to LM MLP and DeltaNet
    qkv/z/out_proj, except layers 0, 1, 30 and 31 (`--w4a8-int8-layers`), which stay int8. Every other big linear is
    int8. Norms, convs, biases, positional/adaLN tensors, DeltaNet a/b and the fp32 heads keep their precision.
    `--keep-bf16 <groups>` skips whole groups; `--weight-only <groups>` adds `full_precision_matrix_mult` (int8
    storage, bf16 matmul). Notebook: `--keep-bf16 vision --weight-only lm,head`.
  - The build JSON records each quantized weight's relative error.

## Contracts

- Runtime memory belongs to ComfyUI: weights move only through `JeverationModel.load_*` (`load_models_gpu` with an
  estimate). No `.to(device)` of modules, `empty_cache`, `no_grad`/`inference_mode` wrappers in `jeveration/`
  (a test enforces it).
- Never change `scripts/*.py` or `jeveration/*.py` without regenerating the notebook with `tools/build_notebook.py`; a
  test enforces byte identity of every embedded file.
- The notebook pins ComfyUI to a commit, reads `HF_TOKEN` from Kaggle Secrets, validates the published bf16 file
  first (it stops if that fails), and uploads a quantized variant only when it passes the blocking gates (code KL,
  decoder PSNR). Before each upload it writes the model card with the measured table. It deletes each file after
  upload. The owner runs it; agents do not start or poll Kaggle runs.
- Gates: code KL ≤ 0.02 / 0.04 / 0.10 (bf16 / int8 / W4A8) and decoder PSNR ≥ 40 dB block; dense gates are advisory.
  T4 is sm75, so its W4A8 numbers use dequantized weights. The int8-activation W4A8 kernel needs sm80+, so a W4A8 gate
  with A8 needs an L4 or better.
- No weights are ever downloaded to the workstation for this pack's checks: tests use tiny synthetic tensors and the
  real bf16 header (`tests/fixtures/bf16_header.json`).

## Checks

```bash
../../venv/bin/python -m unittest discover -s tests -v
```

Keep private workstation paths, secrets and machine-tied benchmarks out of published files.
