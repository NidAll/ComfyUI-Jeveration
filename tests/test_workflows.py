"""Example workflows: what tools/build_workflows.py writes, and valid for ComfyUI's own prompt validator."""
import asyncio
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMFY = ROOT.parents[1]
for p in (str(COMFY), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _builder():
    spec = importlib.util.spec_from_file_location("build_workflows", ROOT / "tools" / "build_workflows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class WorkflowFiles(unittest.TestCase):
    def test_files_match_the_builder(self):
        B = _builder()
        files = B.build()
        on_disk = sorted(p.name for p in (ROOT / "example_workflows").glob("*.json"))
        self.assertEqual(on_disk, sorted(files), "run tools/build_workflows.py")
        for name, text in files.items():
            self.assertEqual((ROOT / "example_workflows" / name).read_text(encoding="utf-8"), text,
                             f"{name} is stale: run tools/build_workflows.py")

    def test_ui_and_api_agree(self):
        for ui_path in sorted((ROOT / "example_workflows").glob("*.json")):
            if ui_path.stem.endswith("_api"):
                continue
            ui = json.loads(ui_path.read_text())
            api = json.loads(ui_path.with_name(ui_path.stem + "_api.json").read_text())
            for n in ui["nodes"]:
                if n["type"] == "MarkdownNote":
                    continue
                a = api[str(n["id"])]
                self.assertEqual(a["class_type"], n["type"])
                widget_values = [v for k, v in a["inputs"].items() if not isinstance(v, list)]
                self.assertEqual([v for v in n["widgets_values"] if v not in ("fixed", "randomize", "image")
                                  or v in widget_values], widget_values, f"{ui_path.name} node {n['id']}")
            for lid, src, out, dst, slot, typ in ui["links"]:
                dst_node = next(n for n in ui["nodes"] if n["id"] == dst)
                self.assertEqual(api[str(dst)]["inputs"][dst_node["inputs"][slot]["name"]], [str(src), out])

    def test_comfy_validator_accepts_every_api_workflow(self):
        try:
            import execution
            import folder_paths
            import nodes
        except Exception as e:      # pragma: no cover
            self.skipTest(f"ComfyUI not importable: {e}")

        async def run(model_dir):
            await nodes.init_builtin_extra_nodes()
            self.assertTrue(await nodes.load_custom_node(str(ROOT)))
            folder_paths.add_model_folder_path("jeveration", model_dir)
            out = {}
            for f in sorted((ROOT / "example_workflows").glob("*_api.json")):
                out[f.name] = await execution.validate_prompt("test", json.loads(f.read_text()), None)
            return out

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / _builder().MODEL).touch()      # the combo lists files; an empty one is enough to validate
            try:
                results = asyncio.run(run(d))
            finally:
                paths = folder_paths.folder_names_and_paths.get("jeveration", ([],))[0]
                if d in paths:
                    paths.remove(d)
                folder_paths.filename_list_cache.pop("jeveration", None)
        self.assertEqual(len(results), 4)
        for name, r in results.items():
            self.assertTrue(r[0], f"{name}: {r[1]} {r[3]}")


if __name__ == "__main__":
    unittest.main()
