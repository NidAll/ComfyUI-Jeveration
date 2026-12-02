#!/usr/bin/env python3
"""Write the example workflows (UI and API format) to example_workflows/.

Widget values are ordered from the nodes' own V3 schemas, so a workflow cannot drift from the node definitions; a
test checks the files are what this script writes.

    PYTHONPATH=../.. ../../venv/bin/python tools/build_workflows.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "example_workflows"
MODEL = "jeveration_int8_convrot.safetensors"
W, H = 380, 260           # default node size


def _schemas():
    for p in (str(ROOT.parents[1]), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from jeveration import nodes as N
    return {n.define_schema().node_id: n.define_schema() for n in N.NODES}


# core nodes: (inputs [(name, type)], widgets [name], outputs [(name, type)])
CORE = {
    "LoadImage": ([], ["image", "upload"], [("IMAGE", "IMAGE"), ("MASK", "MASK")]),
    "SaveImage": ([("images", "IMAGE")], ["filename_prefix"], []),
    "PreviewImage": ([("images", "IMAGE")], [], []),
    "MarkdownNote": ([], ["text"], []),
}


class Graph:
    def __init__(self, schemas):
        self.s, self.nodes, self.links = schemas, [], []

    def spec(self, kind):
        """-> ([(input, type)], [widget names, incl. control_after_generate], [(output, type)])"""
        if kind in CORE:
            return CORE[kind]
        sch = self.s[kind]
        links, widgets = [], []
        for i in sch.inputs:
            t = i.get_io_type()
            if t in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"):
                widgets.append(i.id)
                if getattr(i, "control_after_generate", None):
                    widgets.append(f"{i.id}:control")
            else:
                links.append((i.id, t))
        return links, widgets, [(o.display_name or o.get_io_type(), o.get_io_type()) for o in sch.outputs]

    def add(self, kind, pos, values=None, size=(W, H), title=None):
        links, widgets, outs = self.spec(kind)
        values = values or {}
        unknown = set(values) - set(widgets) - {i for i, _ in links}
        if unknown:
            raise KeyError(f"{kind}: unknown inputs {unknown}")
        defaults = {}
        if kind in self.s:
            defaults = {i.id: getattr(i, "default", None) for i in self.s[kind].inputs}
        wv = []
        for w in widgets:
            if w.endswith(":control"):
                wv.append(values.get(w, "randomize"))
            elif w == "upload":
                wv.append("image")
            else:
                v = values.get(w, defaults.get(w))
                if v is None:
                    raise ValueError(f"{kind}.{w} needs a value")
                wv.append(v)
        node = {"id": len(self.nodes) + 1, "type": kind, "pos": list(pos), "size": list(size), "flags": {},
                "order": len(self.nodes), "mode": 0,
                "inputs": [{"name": n, "type": t, "link": None} for n, t in links],
                "outputs": [{"name": n, "type": t, "links": []} for n, t in outs],
                "properties": {"Node name for S&R": kind}, "widgets_values": wv}
        title = title or (self.s[kind].display_name if kind in self.s else None)
        if title:
            node["title"] = title
        node["_values"] = {w: v for w, v in zip(widgets, wv) if not w.endswith(":control") and w != "upload"}
        self.nodes.append(node)
        return node

    def link(self, src, out_slot, dst, input_name):
        lid = len(self.links) + 1
        o = src["outputs"][out_slot]
        slot = next(k for k, i in enumerate(dst["inputs"]) if i["name"] == input_name)
        if dst["inputs"][slot]["type"] != o["type"]:
            raise TypeError(f"{src['type']}[{out_slot}] {o['type']} -> {dst['type']}.{input_name}")
        o["links"].append(lid)
        dst["inputs"][slot]["link"] = lid
        self.links.append([lid, src["id"], out_slot, dst["id"], slot, o["type"]])

    def ui(self):
        nodes = [{k: v for k, v in n.items() if k != "_values"} for n in self.nodes]
        return {"last_node_id": len(nodes), "last_link_id": len(self.links), "nodes": nodes, "links": self.links,
                "groups": [], "config": {}, "extra": {"ds": {"scale": 0.9, "offset": [0, 0]}}, "version": 0.4}

    def api(self):
        out = {}
        for n in self.nodes:
            if n["type"] == "MarkdownNote":
                continue
            inputs = dict(n["_values"])
            for slot, i in enumerate(n["inputs"]):
                link = next((l for l in self.links if l[3] == n["id"] and l[4] == slot), None)
                if link:
                    inputs[i["name"]] = [str(link[1]), link[2]]
            out[str(n["id"])] = {"class_type": n["type"], "inputs": inputs,
                                 "_meta": {"title": n.get("title", n["type"])}}
        return out


SETUP = ("Put `" + MODEL + "` (or the bf16 file) from "
         "[NidAll/Jeveration-ComfyUI](https://huggingface.co/NidAll/Jeveration-ComfyUI) in `ComfyUI/models/jeveration/`.")


def text_to_image(g):
    g.add("MarkdownNote", (40, 360), {"text": "## Jeveration: text to image\n\n" + SETUP + "\n\nOne backbone pass "
          "gives 128 image codes; the TA-TiTok decoder turns them into a 512x512 image. The loader's `tasks` "
          "setting skips the vision tower, which text to image does not use."}, size=(380, 220))
    load = g.add("JeverationLoader", (40, 60), {"model_name": MODEL, "tasks": "text_to_image"}, size=(380, 130))
    t2i = g.add("JeverationTextToImage", (460, 60), {
        "prompt": "a lighthouse on a rocky coast at dusk, warm light in the windows, waves breaking, oil painting",
        "seed": 42, "seed:control": "fixed"})
    save = g.add("SaveImage", (880, 60), {"filename_prefix": "Jeveration/t2i"}, size=(420, 460))
    g.link(load, 0, t2i, "jeveration")
    g.link(t2i, 0, save, "images")


def image_to_image(g):
    g.add("MarkdownNote", (40, 520), {"text": "## Jeveration: image to image\n\n" + SETUP + "\n\n`task`:\n"
          "- `anime`, `ghibli`, `watercolor`: restyle a photo\n- `colorize`: color a grayscale photo\n"
          "- `hed` (soft edges), `depth`: draw an image from an edge or depth map; write what it shows in `caption`\n\n"
          "The source is resized and centre-cropped to 512x512."}, size=(380, 260))
    load = g.add("JeverationLoader", (40, 60), {"model_name": MODEL, "tasks": "text_and_image_to_image"},
                 size=(380, 130))
    img = g.add("LoadImage", (40, 220), {"image": "example.png"}, size=(380, 260))
    i2i = g.add("JeverationImageToImage", (460, 60), {"task": "ghibli", "seed": 42, "seed:control": "fixed"},
                size=(380, 320))
    save = g.add("SaveImage", (880, 60), {"filename_prefix": "Jeveration/i2i"}, size=(420, 460))
    g.link(load, 0, i2i, "jeveration")
    g.link(img, 0, i2i, "image")
    g.link(i2i, 0, save, "images")


def dense_prediction(g):
    g.add("MarkdownNote", (40, 520), {"text": "## Jeveration: dense prediction\n\n" + SETUP + "\n\n**Load a photo "
          "of an indoor room** in place of `example.png` (a drawing, kept only so the workflow opens). The dense "
          "heads were trained only on NYUv2 rooms, 4:3 landscape: portraits, illustrations and outdoor pictures give "
          "noisy maps, and other aspect ratios are stretched to 768x576.\n\nOutputs: segmentation (13 room "
          "classes), metric depth and surface normals at the input size; `depth_meters` (a MASK) holds depth in "
          "meters. The loader's `tasks` setting skips the image decoders."},
          size=(380, 300))
    load = g.add("JeverationLoader", (40, 60), {"model_name": MODEL, "tasks": "dense_prediction"}, size=(380, 130))
    img = g.add("LoadImage", (40, 220), {"image": "example.png"}, size=(380, 260))
    dense = g.add("JeverationDensePredict", (460, 60), size=(380, 240))
    for k, (name, x) in enumerate((("segmentation", 880), ("depth", 1220), ("normals", 1560))):
        prev = g.add("PreviewImage", (x, 60), size=(320, 360), title=f"Preview {name}")
        g.link(dense, k, prev, "images")
    g.link(load, 0, dense, "jeveration")
    g.link(img, 0, dense, "image")


def decode_codes(g):
    g.add("MarkdownNote", (40, 360), {"text": "## Jeveration: decode the same codes again\n\n" + SETUP + "\n\nThe "
          "decoder reads a text as well as the codes. **Decode Codes** re-decodes one set of codes with a different "
          "text, without running the backbone again."}, size=(380, 200))
    load = g.add("JeverationLoader", (40, 60), {"model_name": MODEL, "tasks": "text_to_image"}, size=(380, 130))
    t2i = g.add("JeverationTextToImage", (460, 60), {"prompt": "a small wooden cabin in a pine forest, morning fog",
                                                     "seed": 7, "seed:control": "fixed"})
    first = g.add("PreviewImage", (880, 60), size=(320, 360), title="Preview original text")
    dec = g.add("JeverationDecodeCodes", (460, 380), {"text_override": "a small wooden cabin in a pine forest, "
                                                      "deep winter snow, night"}, size=(380, 180))
    second = g.add("PreviewImage", (1220, 60), size=(320, 360), title="Preview new text")
    g.link(load, 0, t2i, "jeveration")
    g.link(t2i, 0, first, "images")
    g.link(load, 0, dec, "jeveration")
    g.link(t2i, 1, dec, "codes")
    g.link(dec, 0, second, "images")


WORKFLOWS = {"01_text_to_image": text_to_image, "02_image_to_image": image_to_image,
             "03_dense_prediction": dense_prediction, "04_decode_codes_again": decode_codes}


def build():
    """-> {file name: text}"""
    schemas = _schemas()
    files = {}
    for name, fn in WORKFLOWS.items():
        g = Graph(schemas)
        fn(g)
        files[f"{name}.json"] = json.dumps(g.ui(), indent=2) + "\n"
        files[f"{name}_api.json"] = json.dumps(g.api(), indent=2) + "\n"
    return files


def main():
    OUT.mkdir(exist_ok=True)
    for name, text in build().items():
        (OUT / name).write_text(text, encoding="utf-8")
        print("wrote", OUT.name + "/" + name)


if __name__ == "__main__":
    main()
