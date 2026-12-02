# Native Jeveration owner

Native ComfyUI pack for Jeveration (frozen Qwen3.5-4B + rank-256 LoRA that returns a 512² image, an image-to-image result
or dense maps in one backbone pass) and its Kaggle conversion notebook. Plan and evidence: [docs/PLAN.md](docs/PLAN.md).

Keep the runtime, nodes, conversion script, notebook and tests in this package. Do not edit ComfyUI core and do not
monkey-patch `comfy.model_detection` or `comfy.supported_models`. Import the native `comfy.text_encoders.qwen35` layers
instead of copying them.

## Status

Phase 1 is done: the conversion script (`inspect`, `reference`, `build --variant bf16`) and the Kaggle notebook exist.
No nodes are implemented yet, so `__init__.py` registers nothing. The int8_convrot and w4a8_convrot builds are phase 4.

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
  `config` (JSON) and `prompt_ids` (JSON: chat-template head/tail/mid ids and pad id, computed with the HF tokenizer).
- Precision (bf16 variant): fp32 for `jev.code_head`, `jev.code_wide`, `jev.z_in`, `jev.z_pos`, `jev.mask_emb`,
  `jev.dense_*`, `jev.lat_*`; fp16 for `jev.codebook`; bf16 for everything else.

## Contracts

- Never change `scripts/quantize_jeveration.py` without regenerating the notebook with `tools/build_notebook.py`; the
  notebook embeds the script byte-identically and a test enforces it.
- The notebook reads `HF_TOKEN` from Kaggle Secrets, publishes privately to `NidAll/Jeveration-ComfyUI`, writes the
  README model card before uploading, and deletes each built file after upload. The owner runs it; agents do not
  start or poll Kaggle runs.
- The reference harness is fp32, without autocast, with layers split across the listed devices. Gold random states are
  recorded so that no RNG has to match.
- No weights are ever downloaded to the workstation for this pack's checks: tests use tiny synthetic tensors.

## Checks

```bash
../../venv/bin/python -m unittest discover -s tests -v
```

Keep private workstation paths, secrets and machine-tied benchmarks out of published files.
