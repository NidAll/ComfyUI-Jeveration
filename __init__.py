"""ComfyUI-Jeveration: native Jeveration nodes (text to image, image to image, dense prediction)."""
from comfy_api.latest import ComfyExtension


class JeverationExtension(ComfyExtension):
    async def get_node_list(self):
        from .jeveration.nodes import NODES
        return NODES


async def comfy_entrypoint():
    return JeverationExtension()
