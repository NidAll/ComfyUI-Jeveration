"""Synthetic CPU tests of the conversion script (tiny fake checkpoints; no downloads)."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


Q = _load("quantize_jeveration", ROOT / "scripts" / "quantize_jeveration.py")
NB = _load("build_notebook", ROOT / "tools" / "build_notebook.py")

# Qwen/Qwen3.5-4B @ 851bf6e text_config (the fields the script reads)
QWEN35_4B = dict(hidden_size=2560, intermediate_size=9216, head_dim=256, num_attention_heads=16, num_key_value_heads=4,
                 linear_num_key_heads=16, linear_key_head_dim=128, linear_num_value_heads=32, linear_value_head_dim=128,
                 attn_output_gate=True,
                 layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)])

TINY = dict(hidden_size=8, intermediate_size=12, head_dim=4, num_attention_heads=2, num_key_value_heads=1,
            linear_num_key_heads=2, linear_key_head_dim=2, linear_num_value_heads=2, linear_value_head_dim=2,
            attn_output_gate=True, layer_types=["linear_attention", "full_attention"])
RANK = 2
# ConvRot-compatible dims (every K a multiple of 256) for the quantized builds
TINY_Q = dict(hidden_size=256, intermediate_size=512, head_dim=64, num_attention_heads=4, num_key_value_heads=1,
              linear_num_key_heads=2, linear_key_head_dim=64, linear_num_value_heads=2, linear_value_head_dim=128,
              attn_output_gate=True, layer_types=["linear_attention", "full_attention"])


def g(*shape, seed=[0]):
    seed[0] += 1
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed[0]))


def make_fixture(root, shared_trunk, cfg=TINY):
    root = Path(root)
    qd, jd, td, cd = (root / n for n in ("qwen", "jev", "tat", "clip"))
    for d in (qd, jd, td, cd):
        d.mkdir()
    (qd / "config.json").write_text(json.dumps({"text_config": cfg, "vision_config": {"depth": 1}}))
    (qd / "tokenizer.json").write_text('{"model": "tiny"}')
    h = cfg["hidden_size"]
    lm = {"model.language_model.embed_tokens.weight": g(20, h), "model.language_model.norm.weight": g(h)}
    for m, (o, i) in Q.lora_shapes(cfg).items():
        lm[f"model.language_model.{m}.weight"] = g(o, i)
    lm.update({"model.language_model.layers.0.linear_attn.in_proj_a.weight": g(2, h),
               "model.language_model.layers.0.linear_attn.A_log": g(2),
               "model.language_model.layers.0.linear_attn.conv1d.weight": g(8, 1, 4),
               "model.language_model.layers.1.self_attn.q_norm.weight": g(cfg["head_dim"]),
               "model.language_model.layers.1.input_layernorm.weight": g(h)})
    lm = {k: v.to(torch.bfloat16) for k, v in lm.items()}
    keys = sorted(lm)
    save_file({k: lm[k] for k in keys[: len(keys) // 2]}, str(qd / "model-00001-of-00002.safetensors"))
    save_file({k: lm[k] for k in keys[len(keys) // 2:]}
              | {"model.visual.blocks.0.attn.qkv.weight": g(6, 2).bfloat16(), "mtp.fc.weight": g(8, 16).bfloat16()},
              str(qd / "model-00002-of-00002.safetensors"))
    ema = {}
    for m, (o, i) in Q.lora_shapes(cfg).items():
        ema[f"lm.{m}.lora_A"] = g(RANK, i)
        ema[f"lm.{m}.lora_B"] = g(o, RANK)
    ema.update({"z_in.weight": g(8, 4), "z_pos": g(3, 8), "mask_emb": g(4), "code_wide.weight": g(16, 6),
                "head.blocks.0.qkv.weight": g(18, 6), "t_mlp.net.0.weight": g(8, 4), "dense_heads.seg.0.weight": g(5, 8)})
    torch.save({"ema": ema, "lat_mean": g(64), "lat_std": g(64).abs()}, jd / "jeveration.pt")
    plain = {"transformer.0.attn.in_proj_weight": g(6, 2), "transformer.0.attn.in_proj_bias": g(6),
             "transformer.0.mlp.c_fc.weight": g(4, 2), "ffn.0.weight": g(12, 2, 1, 1), "conv_out.weight": g(3, 3, 3, 3)}
    source = {k: (v.clone() if shared_trunk else v + 1) for k, v in plain.items()}
    source["cond_in.0.weight"] = g(4, 3, 3, 3)
    torch.save({"ema_plain": plain}, jd / "decoder512.pt")
    torch.save({"ema_plain": source}, jd / "source_decoder512.pt")
    save_file({"quantize.embedding.weight": g(8192, 64), "encoder.x": g(2)}, str(td / "model.safetensors"))
    save_file({"token_embedding.weight": g(10, 6), "positional_embedding": g(5, 6),
               "transformer.resblocks.0.attn.in_proj_weight": g(18, 6), "transformer.resblocks.0.attn.in_proj_bias": g(18),
               "transformer.resblocks.0.attn.out_proj.weight": g(6, 6), "transformer.resblocks.0.ln_1.weight": g(6),
               "transformer.resblocks.0.mlp.c_fc.weight": g(24, 6), "transformer.resblocks.0.mlp.c_proj.bias": g(6),
               "ln_final.weight": g(6), "ln_final.bias": g(6), "text_projection": g(6, 4), "logit_scale": g(1),
               "visual.conv1.weight": g(4, 3, 2, 2)}, str(cd / "open_clip_model.safetensors"))
    pid = root / "prompt_ids.json"
    pid.write_text(json.dumps({"t2i_head": [1, 2], "t2i_tail": [3], "src_head": [1], "src_mid": [4], "src_tail": [3],
                               "pad_id": 0}))
    return types.SimpleNamespace(jeveration_dir=str(jd), qwen_dir=str(qd), tatitok_dir=str(td), clip_dir=str(cd),
                                 out_dir=str(root / "out"), merge_device="cpu", prompt_ids=str(pid), variants="bf16",
                                 no_verify=False, sha256=True), lm, ema, plain, source


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self._rank = Q.LORA_RANK
        Q.LORA_RANK = RANK

    def tearDown(self):
        Q.LORA_RANK = self._rank

    def test_streaming_writer_round_trip(self):
        ts = {"a": torch.randn(3, 5).bfloat16(), "b": torch.arange(7, dtype=torch.int8), "c": torch.tensor(1.5),
              "d": torch.randn(2, 2).half(), "e": torch.frombuffer(bytearray(b"xyz"), dtype=torch.uint8), "f": torch.zeros(0, 4)}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.safetensors"
            entries = [Q.Entry(k, v.dtype, v.shape, lambda v=v: v) for k, v in ts.items()]
            size = Q.write_safetensors_streaming(p, entries, {"k": "v"}, progress=False)
            self.assertEqual(size, p.stat().st_size)
            self.assertFalse(p.with_name("x.safetensors.partial").exists())
            with safe_open(str(p), "pt") as f:
                self.assertEqual(f.metadata(), {"k": "v"})
                for k, v in ts.items():
                    self.assertTrue(torch.equal(f.get_tensor(k), v), k)
            bad = [Q.Entry("a", torch.float32, (3, 5), lambda: ts["a"])]
            with self.assertRaises(ValueError):
                Q.write_safetensors_streaming(p, bad, progress=False)

    def test_lora_budget_of_the_released_checkpoint(self):
        Q.LORA_RANK = 256
        shapes = Q.lora_shapes(QWEN35_4B)
        self.assertEqual(len(shapes), 32 * 3 + 8 * 4 + 24 * 3)
        n = sum(256 * (o + i) for o, i in shapes.values())
        self.assertEqual(n, 487_587_840)

    def test_check_lora_rejects_a_missing_module(self):
        with tempfile.TemporaryDirectory() as d:
            args, _, ema, _, _ = make_fixture(d, True)
            ema = dict(ema)
            del ema["lm.layers.0.mlp.up_proj.lora_A"], ema["lm.layers.0.mlp.up_proj.lora_B"]
            with self.assertRaises(AssertionError):
                Q.check_lora(ema, TINY)

    def _build(self, shared):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        args, lm, ema, plain, source = make_fixture(d.name, shared)
        Q.cmd_build(args)
        path = Path(args.out_dir) / "jeveration_bf16.safetensors"
        f = safe_open(str(path), "pt")
        return args, f, lm, ema, plain, source

    def test_build_bf16_layout_and_lora_merge(self):
        args, f, lm, ema, plain, source = self._build(shared=True)
        keys = set(f.keys())
        md = f.metadata()
        self.assertEqual(md["format"], "comfy-jeveration-v1")
        self.assertEqual(md["variant"], "bf16")
        self.assertEqual(json.loads(md["prompt_ids"])["pad_id"], 0)
        self.assertEqual(json.loads(md["config"])["qwen35_model_type"], "qwen35_4b")
        # merged LoRA, fp32 then one rounding
        for m in Q.lora_shapes(TINY):
            w = lm[f"model.language_model.{m}.weight"].float() + ema[f"lm.{m}.lora_B"] @ ema[f"lm.{m}.lora_A"]
            self.assertTrue(torch.equal(f.get_tensor(f"lm.model.{m}.weight"), w.bfloat16()), m)
        # untouched LM tensors, vision tower, dropped tensors
        self.assertTrue(torch.equal(f.get_tensor("lm.model.layers.0.linear_attn.A_log"),
                                    lm["model.language_model.layers.0.linear_attn.A_log"]))
        self.assertIn("lm.visual.blocks.0.attn.qkv.weight", keys)
        self.assertFalse(any(k.startswith(("mtp", "lm.mtp")) for k in keys))
        # precision routing of the heads
        self.assertEqual(f.get_tensor("jev.code_wide.weight").dtype, torch.float32)
        self.assertEqual(f.get_tensor("jev.z_pos").dtype, torch.float32)
        self.assertEqual(f.get_tensor("jev.dense_heads.seg.0.weight").dtype, torch.float32)
        self.assertEqual(f.get_tensor("jev.head.blocks.0.qkv.weight").dtype, torch.bfloat16)
        self.assertEqual(f.get_tensor("jev.codebook").dtype, torch.float16)
        self.assertEqual(f.get_tensor("jev.lat_std").dtype, torch.float32)
        # decoders: renamed, shared trunk stored once
        self.assertIn("decoder.transformer.0.attn.in_proj.weight", keys)
        self.assertIn("decoder.ffn.conv.weight", keys)
        self.assertEqual(md["source_decoder_shares_trunk"], "true")
        self.assertEqual({k for k in keys if k.startswith("source_decoder.")}, {"source_decoder.cond_in.0.weight"})
        # CLIP text tower split into q/k/v
        w = torch.load(Path(args.jeveration_dir) / "decoder512.pt")  # noqa: F841  (loads fine with the default pickle)
        clip = safe_open(str(Path(args.clip_dir) / "open_clip_model.safetensors"), "pt")
        ip = clip.get_tensor("transformer.resblocks.0.attn.in_proj_weight")
        for j, n in enumerate(("q_proj", "k_proj", "v_proj")):
            self.assertTrue(torch.equal(f.get_tensor(f"clip_text.text_model.encoder.layers.0.self_attn.{n}.weight"),
                                        ip[j * 6:(j + 1) * 6].bfloat16()))
        self.assertFalse(any("text_projection" in k or "logit_scale" in k or "visual.conv1" in k for k in keys))
        self.assertEqual(bytes(f.get_tensor("tokenizer.qwen_json").tolist()), b'{"model": "tiny"}')
        info = json.loads((Path(args.out_dir) / "jeveration_bf16.json").read_text())
        self.assertEqual(info["merged"], len(Q.lora_shapes(TINY)))
        self.assertEqual(len(info["sha256"]), 64)

    def test_build_keeps_both_trunks_when_they_differ(self):
        _, f, _, _, plain, _ = self._build(shared=False)
        self.assertEqual(f.metadata()["source_decoder_shares_trunk"], "false")
        self.assertIn("source_decoder.transformer.0.attn.in_proj.weight", set(f.keys()))

    def test_unknown_variant_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            args, *_ = make_fixture(d, True)
            with self.assertRaises(SystemExit):
                Q.plan_checkpoint(args, "nf4")
            args.keep_bf16 = "visoin"
            with self.assertRaises(SystemExit):
                Q.plan_checkpoint(args, "int8_convrot")

    def test_weight_only_groups_are_flagged_per_layer(self):
        f, info, _, _ = self._build_quant("int8_convrot", "pure", weight_only="lm")
        layout = json.loads(f.metadata()["quant_layout"])
        self.assertEqual(layout["weight_only"], ["lm"])
        conf = lambda k: json.loads(bytes(f.get_tensor(k).tolist()))                     # noqa: E731
        self.assertTrue(conf("lm.model.layers.0.mlp.down_proj.comfy_quant")["full_precision_matrix_mult"])
        self.assertTrue(conf("lm.model.layers.1.self_attn.q_proj.comfy_quant")["full_precision_matrix_mult"])
        self.assertNotIn("full_precision_matrix_mult", conf("lm.model.embed_tokens.comfy_quant"))
        self.assertGreater(info["quantized"]["lm/int8/weight_only"], 0)
        with tempfile.TemporaryDirectory() as d:
            args, *_ = make_fixture(d, True, TINY_Q)
            args.weight_only, args.keep_bf16 = "lm,visoin", "vision,head,decoder,clip_text"
            with self.assertRaises(SystemExit):
                Q.plan_checkpoint(args, "int8_convrot")

    def _build_quant(self, variant, codec, weight_only=""):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        args, lm, ema, *_ = make_fixture(d.name, True, TINY_Q)
        args.variants, args.codec, args.w4a8_int8_layers = variant, codec, ""
        args.weight_only = weight_only
        args.keep_bf16 = "vision,head,decoder,clip_text"          # the fixture's other modules are too narrow for ConvRot
        Q.cmd_build(args)
        out = Path(args.out_dir)
        return safe_open(str(out / f"jeveration_{variant}.safetensors"), "pt"), \
            json.loads((out / f"jeveration_{variant}.json").read_text()), lm, ema

    def test_quantized_builds_load_natively(self):
        """int8 / W4A8 ConvRot builds: native comfy_quant fields that ComfyUI's ops dequantize to the merged weight"""
        try:
            import comfy.ops
            import comfy.utils
        except ImportError:
            self.skipTest("ComfyUI is not importable")
        for variant, codec, tol in (("int8_convrot", "pure", 0.02), ("w4a8_convrot", "pure", 0.15),
                                    ("int8_convrot", "auto", 0.02), ("w4a8_convrot", "auto", 0.15)):
            with self.subTest(variant=variant, codec=codec):
                f, info, lm, ema = self._build_quant(variant, codec)
                md = f.metadata()
                self.assertEqual(md["variant"], variant)
                layout = json.loads(md["quant_layout"])
                self.assertEqual(layout["keep_bf16"], ["vision", "head", "decoder", "clip_text"])
                self.assertEqual(info["quantized"], layout["counts"])
                sd = {k: f.get_tensor(k) for k in f.keys() if k.startswith("lm.model.")}
                quant = comfy.utils.detect_layer_quantization(sd, "")
                fmts = {json.loads(bytes(sd[k].tolist()))["format"] for k in sd if k.endswith(".comfy_quant")}
                self.assertEqual(fmts, {"int8_tensorwise"} if variant == "int8_convrot" else {"int8_tensorwise", "asym_w4a8_int8"})
                self.assertTrue(quant)
                ops = comfy.ops.mixed_precision_ops(quant, torch.bfloat16)
                for m in ("layers.0.mlp.down_proj", "layers.0.linear_attn.in_proj_qkv", "layers.1.self_attn.q_proj"):
                    w = lm[f"model.language_model.{m}.weight"].float() + ema[f"lm.{m}.lora_B"] @ ema[f"lm.{m}.lora_A"]
                    lin = ops.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.bfloat16)
                    holder = torch.nn.Module()
                    holder.lin = lin
                    prefix = f"lm.model.{m}."
                    holder.load_state_dict({"lin." + k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)},
                                           strict=False, assign=True)
                    rel = ((holder.lin.weight.dequantize().float() - w).norm() / w.norm()).item()
                    kind = "int8" if variant == "int8_convrot" or "self_attn" in m else "w4a8"
                    self.assertLess(rel, 0.02 if kind == "int8" else tol, m)
                    self.assertAlmostEqual(info["quant_error"][f"lm.model.{m}.weight"], rel, places=2)
                self.assertEqual(f.get_tensor("lm.model.embed_tokens.weight").dtype, torch.int8)
                self.assertEqual(f.get_tensor("lm.model.layers.0.linear_attn.in_proj_a.weight").dtype, torch.bfloat16)

    def test_unknown_open_clip_key_raises(self):
        with self.assertRaises(KeyError):
            Q.open_clip_text_to_hf({"transformer.resblocks.0.attn.weird": (2,)})

    def test_inspect_reports_shared_trunk_and_lora(self):
        with tempfile.TemporaryDirectory() as d:
            args, *_ = make_fixture(d, True)
            args.verify_sha = False
            rep = Q.cmd_inspect(args)
            self.assertTrue(rep["source_decoder_shares_trunk"])
            self.assertEqual(rep["jeveration"]["lora_params"], sum(RANK * (o + i) for o, i in Q.lora_shapes(TINY).values()))
            self.assertIn("mtp.fc", rep["qwen_key_prefixes"])

    def test_notebook_embeds_the_pack_byte_identically(self):
        for nb in (NB.NOTEBOOK, NB.SWEEP_NOTEBOOK):
            files = NB.embedded_files(nb)
            self.assertEqual(set(files), set(NB.pack_files()), f"run tools/build_notebook.py: {nb.name} is stale")
            for rel, src in files.items():
                self.assertEqual(src, (ROOT / rel).read_text(encoding="utf-8"),
                                 f"run tools/build_notebook.py after changing {rel} ({nb.name})")

if __name__ == "__main__":
    unittest.main()
