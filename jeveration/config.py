"""Fixed structure of the released Jeveration checkpoint. Wordings, task ids and dense settings are read from the
checkpoint's own metadata (`config["jeveration"]`), so the pack and the file never disagree."""
import numpy as np

FORMAT = "comfy-jeveration-v1"
MODEL_FOLDER = "jeveration"

NUM_CODES = 128            # decision tokens = codes per image
CODE_DIM = 64
CODEBOOK_SIZE = 8192
MASK_PROB = 0.6            # trained share of masked positions in the random state
STATE_NOISE = 0.1          # trained Gaussian noise on the random state
IMAGE_SIZE = 512
MAX_PROMPT_TOKENS = 128

HEAD_WIDTH, HEAD_DEPTH, HEAD_HEADS = 2048, 8, 16
COND_DIM, TIME_DIM = 512, 256

DENSE_INPUT_HW = (576, 768)
DENSE_CELL = 32
DENSE_SUB = 8
DENSE_HEAD_WIDTH = 1024
DENSE_TASKS = ("seg", "depth", "normal")
DENSE_CHANNELS = {"seg": 13, "depth": 1, "normal": 3}
NYU13 = ("bed", "books", "ceiling", "chair", "floor", "furniture", "objects", "picture", "sofa", "table", "tv", "wall", "window")
# Fallback only: checkpoints carry these in their metadata.
DENSE_INSTRUCTIONS = {
    "seg": "Segment the image: give every pixel one of these classes: " + ", ".join(NYU13) + ".",
    "depth": "Estimate the depth of every pixel of the image, in meters.",
    "normal": "Estimate the surface normal of every pixel of the image.",
}

DECODER_WIDTH, DECODER_LAYERS, DECODER_HEADS, DECODER_PATCH = 1024, 24, 16, 16
DECODER_GATE_EVERY = 4
CLIP_TEXT_CONFIG = {"num_hidden_layers": 12, "hidden_size": 768, "num_attention_heads": 12, "intermediate_size": 3072,
                    "hidden_act": "quick_gelu", "max_position_embeddings": 77, "eos_token_id": 49407}
CLIP_CONTEXT, CLIP_SOT, CLIP_EOT, CLIP_PAD = 77, 49406, 49407, 0     # open_clip pads with 0, not with EOT

# Defaults when a checkpoint's metadata lacks them (they match the released model).
I2I_TASKS = ("hed", "depth", "colorize", "anime", "ghibli", "watercolor")

# Colours of the paper's figures, one per NYU13 class; depth ramp near -> far.
PALETTE = np.array([[230, 159, 0], [204, 121, 167], [240, 228, 186], [213, 94, 0], [166, 118, 82], [86, 180, 233], [0, 158, 115],
                    [240, 200, 60], [180, 70, 110], [120, 90, 200], [40, 40, 40], [200, 205, 215], [110, 200, 230]],
                   dtype=np.uint8)
DEPTH_RAMP = np.array([[252, 253, 191], [252, 137, 97], [183, 55, 121], [81, 18, 124], [0, 0, 4]], dtype=np.float32)
