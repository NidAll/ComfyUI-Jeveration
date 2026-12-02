"""Runtime parity on tiny random models (CPU, fp32): the native-layer runtime against the upstream math.

Run with ComfyUI on the path:  PYTHONPATH=../.. ../../venv/bin/python -m unittest discover -s tests -v
"""
import importlib.util
import json
import re
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
COMFY = ROOT.parents[1]
for p in (str(COMFY), str(ROOT), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import comfy.ops  # noqa: F401
    HAVE_COMFY = True
except Exception:          # pragma: no cover
    HAVE_COMFY = False


def _script():
    spec = importlib.util.spec_from_file_location("quantize_jeveration", ROOT / "scripts" / "quantize_jeveration.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["quantize_jeveration"] = mod
    spec.loader.exec_module(mod)
    return mod


def randomize(module, std=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (std if p.ndim > 1 else 0.3))
    return module


@unittest.skipUnless(HAVE_COMFY, "ComfyUI is not importable")
class BackboneParity(unittest.TestCase):
    L = 8

    @classmethod
    def setUpClass(cls):
        from transformers.models.qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel
        from comfy.text_encoders.qwen35 import Qwen35Transformer, _make_config
        import comfy.ops
        types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(cls.L)]
        dims = dict(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=cls.L, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_key_head_dim=16,
                    linear_num_value_heads=4, linear_value_head_dim=16)
        cfg = Qwen3_5TextConfig(**dims, linear_conv_kernel_dim=4, layer_types=types, rms_norm_eps=1e-6,
                                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                                 "mrope_section": [1, 1, 2], "mrope_interleaved": True},
                                attn_implementation="eager")
        cls.hf = randomize(Qwen3_5TextModel(cfg).float().eval())
        cls.nat = Qwen35Transformer(_make_config("tiny", dict(dims, layer_types=types, rope_theta=10000.0, mrope_section=[1, 1, 2])),
                                    dtype=torch.float32, ops=comfy.ops.manual_cast)
        missing, unexpected = cls.nat.load_state_dict(cls.hf.state_dict(), strict=False)
        assert not missing and not unexpected, (missing, unexpected)

    def upstream(self, x, n_dec, rope_pos=None):
        """jeveration/backbone.py: backbone_forward at batch 1 (no padding)"""
        from transformers.masking_utils import create_causal_mask
        lm = self.hf
        b, n = x.shape[:2]
        pos = torch.arange(n).view(1, 1, -1).expand(4, b, -1)
        block = torch.full((b, n), -1, dtype=torch.long)
        block[:, n - n_dec:] = 0
        full = create_causal_mask(config=lm.config, inputs_embeds=x, attention_mask=torch.ones(b, n, dtype=torch.long),
                                  past_key_values=None, position_ids=pos[0], block_sequence_ids=block)
        pe = lm.rotary_emb(x, pos[1:] if rope_pos is None else rope_pos)
        h = x
        for i, layer in enumerate(lm.layers):
            h = layer(h, position_embeddings=pe, attention_mask=None if lm.config.layer_types[i] == "linear_attention" else full,
                      position_ids=pos[0], past_key_values=None, use_cache=False)
        return lm.norm(h)

    def test_two_pass_equals_the_block_masked_single_pass(self):
        from jeveration.backbone import backbone_step, text_positions
        P, D = 70, 20                         # the prefix crosses a 64-token DeltaNet chunk; more than 8 decision rows
        x = torch.randn(1, P + D, 64, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            ref = self.upstream(x, D)
            pre, st = backbone_step(self.nat, x[:, :P].clone(), text_positions(0, P, "cpu"), None, causal=True)
            dec, _ = backbone_step(self.nat, x[:, P:].expand(3, -1, -1).clone(), text_positions(P, D, "cpu"), st.expand(3), causal=False)
        self.assertLess((pre[0] - ref[0, :P]).abs().max().item(), 1e-4)
        for r in range(3):
            self.assertLess((dec[r] - ref[0, P:]).abs().max().item(), 1e-4)

    def test_image_positions_and_a_branched_suffix(self):
        """dense layout: [head][image block with (t, row, col)][mid] -> suffix (causal) -> queries (bidirectional)"""
        from jeveration.backbone import backbone_step, text_positions
        s, gh, gw, mid, suf, nq = 3, 4, 6, 1, 5, 24
        row, col = torch.arange(gh).repeat_interleave(gw), torch.arange(gw).repeat(gh)
        img = torch.stack([torch.full_like(row, s), s + row, s + col])
        after = s + max(gh, gw)
        pre_pos = torch.cat([text_positions(0, s, "cpu"), img, text_positions(after, mid, "cpu")], 1)
        suf_pos = text_positions(after + mid, suf, "cpu")
        q_pos = torch.stack([torch.full_like(row, after + mid + suf), s + row, s + col])
        all_pos = torch.cat([pre_pos, suf_pos, q_pos], 1)
        n = all_pos.shape[1]
        x = torch.randn(1, n, 64, generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            ref = self.upstream(x, nq, rope_pos=all_pos.unsqueeze(1))
            n_pre = pre_pos.shape[1]
            _, st0 = backbone_step(self.nat, x[:, :n_pre].clone(), pre_pos, None, causal=True)
            _, st1 = backbone_step(self.nat, x[:, n_pre:n_pre + suf].clone(), suf_pos, st0, causal=True)
            _, st_other = backbone_step(self.nat, torch.randn(1, 7, 64), text_positions(after + mid, 7, "cpu"), st0, causal=True)
            hq, _ = backbone_step(self.nat, x[:, -nq:].clone(), q_pos, st1, causal=False)
        self.assertLess((hq[0] - ref[0, -nq:]).abs().max().item(), 1e-4)
        self.assertEqual(st0.length, n_pre)                 # branching left the shared prefix state untouched
        self.assertEqual(st_other.length, n_pre + 7)


@unittest.skipUnless(HAVE_COMFY, "ComfyUI is not importable")
class ModuleParity(unittest.TestCase):
    def test_vision_tower_matches_transformers(self):
        from transformers.models.qwen3_5 import Qwen3_5VisionConfig, Qwen3_5VisionModel
        from comfy.text_encoders.qwen35 import Qwen35VisionModel
        import comfy.ops
        from jeveration.pipeline import patchify
        hf_cfg = Qwen3_5VisionConfig(depth=2, hidden_size=64, num_heads=4, intermediate_size=96, patch_size=16,
                                     temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=48,
                                     num_position_embeddings=64, in_channels=3)
        hf_cfg._attn_implementation = "eager"
        hf = randomize(Qwen3_5VisionModel(hf_cfg).float().eval(), std=0.02)
        nat = Qwen35VisionModel(dict(hidden_size=64, num_heads=4, intermediate_size=96, depth=2, patch_size=16,
                                     temporal_patch_size=2, in_channels=3, spatial_merge_size=2, num_position_embeddings=64,
                                     out_hidden_size=48), dtype=torch.float32, ops=comfy.ops.manual_cast)
        missing, unexpected = nat.load_state_dict(hf.state_dict(), strict=False)
        self.assertEqual((missing, unexpected), ([], []))
        img = torch.randint(0, 256, (1, 64, 96, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(3))
        pv, thw = patchify(img)
        with torch.no_grad():
            ref = hf(pv, grid_thw=thw, return_dict=True).pooler_output
            out = nat(pv, thw)
        self.assertEqual(tuple(out.shape), (2 * 3, 48))
        self.assertLess((out - ref).abs().max().item(), 1e-4)

    def test_image_head_matches_upstream(self):
        import comfy.ops
        import upstream_ref as U
        from jeveration.heads import ImageHead
        args = dict(code_dim=8, n_tok=12, width=64, depth=2, heads=4, cdim=32)
        ref = randomize(U.ImageHead(48, **args).eval())
        mine = ImageHead(48, comfy.ops.manual_cast, torch.float32, None, **args)
        self.assertEqual(mine.load_state_dict({k: v for k, v in ref.state_dict().items()}, strict=True).missing_keys, [])
        hq, st, c = torch.randn(2, 12, 48), torch.randn(2, 12, 8), torch.randn(2, 32)
        with torch.no_grad():
            p0, u0 = ref(hq, st, c)
            p1, u1 = mine(hq, st, c, torch.float32)
        self.assertLess((p0 - p1).abs().max().item(), 1e-4)
        self.assertLess((u0 - u1).abs().max().item(), 1e-4)

    def test_time_and_cond_embeddings_match_upstream(self):
        import comfy.ops
        import upstream_ref as U
        from jeveration.heads import CondEmbed, TimeMLP
        t = torch.tensor([0.3, 0.71])
        for ref, mine in ((U.TimeMLP(40), TimeMLP(40, comfy.ops.manual_cast, torch.float32, None)),
                          (U.CondEmbed(), CondEmbed(comfy.ops.manual_cast, torch.float32, None))):
            randomize(ref)
            mine.load_state_dict(ref.state_dict(), strict=True)
            with torch.no_grad():
                self.assertLess((ref(t) - mine(t)).abs().max().item(), 1e-5)

    def _decoders(self):
        import comfy.ops
        import upstream_ref as U
        from jeveration.decoder import DecoderTrunk, SourceDecoder
        Q = _script()
        dims = dict(width=64, layers=4, heads=4, patch=16, size=64, n_codes=12, code_dim=8)
        ref_src = randomize(U.SourceDecoder(**dims).eval(), std=0.05)
        sd = {Q.decoder_name(k): v for k, v in ref_src.state_dict().items()}
        trunk = DecoderTrunk(comfy.ops.manual_cast, torch.float32, None, **dims)
        res = trunk.load_state_dict({k: v for k, v in sd.items() if not k.startswith("cond_")}, strict=True)
        self.assertEqual(res.missing_keys, [])
        src = SourceDecoder(comfy.ops.manual_cast, torch.float32, None, shared_trunk=True, width=64, layers=4)
        src.load_state_dict({k: v for k, v in sd.items() if k.startswith("cond_")}, strict=True)
        return ref_src, trunk, src

    def test_decoders_match_upstream(self):
        ref_src, trunk, src = self._decoders()
        import upstream_ref as U
        ref_plain = U.TATiTokDecoder(64, 4, 4, 16, 64, 12, 8).eval()
        ref_plain.load_state_dict({k: v for k, v in ref_src.state_dict().items() if not k.startswith("cond_")})
        z, text = torch.randn(2, 12, 8), torch.randn(2, 77, 768)
        source, task = torch.rand(2, 3, 64, 64), torch.tensor([1, 4])
        with torch.no_grad():
            r0 = ref_plain(z.permute(0, 2, 1).unsqueeze(2), text)
            r1 = ref_src(z.permute(0, 2, 1).unsqueeze(2), text, source, task)
            m0 = trunk(z, text, torch.float32)
            m1 = src(trunk, z, text, source, task, torch.float32)
        self.assertEqual(tuple(m0.shape), (2, 3, 64, 64))
        self.assertLess((r0 - m0).abs().max().item(), 1e-4)
        self.assertLess((r1 - m1).abs().max().item(), 1e-4)

    def test_dense_assembly_matches_upstream(self):
        import upstream_ref as U
        from jeveration.heads import assemble
        o = torch.randn(2, 3 * 4, 16 * 16 * 13)
        self.assertTrue(torch.allclose(assemble(o, 3, 4, 8, 13), U.assemble(o, 3, 4, 8, 13)))


@unittest.skipUnless(HAVE_COMFY, "ComfyUI is not importable")
class SamplingAndText(unittest.TestCase):
    def test_random_state_draw_order_matches_upstream(self):
        import math
        from types import SimpleNamespace
        from jeveration.pipeline import random_state
        k, c = 50, 8
        cb, mean, std, mask_emb = torch.randn(k, c).half(), torch.randn(c), torch.rand(c) + 0.5, torch.randn(c)
        heads = SimpleNamespace(codebook_std=lambda dev: (cb.float() - mean) / std, mask_emb=mask_emb)
        model = SimpleNamespace(core=SimpleNamespace(jev=heads))
        s, t = random_state(model, 3, torch.Generator().manual_seed(7))
        g = torch.Generator().manual_seed(7)                  # jeveration/random_state.py
        masked = torch.rand(3, 128, generator=g) < 0.6
        codes = torch.randint(0, k, (3, 128), generator=g)
        ref = torch.where(masked.unsqueeze(-1), mask_emb.view(1, 1, -1).expand(3, 128, -1), ((cb.float() - mean) / std)[codes])
        ref = math.sqrt(1 - 0.01) * ref + 0.1 * torch.randn(ref.shape, generator=g)
        self.assertTrue(torch.equal(s, ref))
        self.assertTrue(torch.equal(t, masked.float().mean(1)))

    def test_open_clip_style_ids(self):
        from types import SimpleNamespace
        from jeveration.loader import JeverationModel
        from jeveration.pipeline import clip_ids
        model = SimpleNamespace(clip_tokenizer=lambda: JeverationModel.clip_tokenizer(SimpleNamespace(_clip_tokenizer=None)))
        ids = clip_ids(model, ["a photo of a cat", "word " * 200], "cpu")
        self.assertEqual(tuple(ids.shape), (2, 77))
        self.assertEqual(ids[0, 0].item(), 49406)
        n = int((ids[0] != 0).sum())
        self.assertEqual(ids[0, n - 1].item(), 49407)
        self.assertTrue((ids[0, n:] == 0).all())               # open_clip pads with 0
        self.assertEqual(ids[1, -1].item(), 49407)


@unittest.skipUnless(HAVE_COMFY, "ComfyUI is not importable")
class CheckpointLayout(unittest.TestCase):
    def test_roots_cover_the_released_bf16_file_exactly(self):
        """the real checkpoint's header (names, shapes) against the three roots built on the meta device"""
        import comfy.ops
        from comfy.text_encoders.qwen35 import QWEN35_VISION_DEFAULTS, _make_config
        from jeveration.decoder import Codec
        from jeveration.loader import ROOT_PREFIXES, CoreRoot, VisionRoot
        fx = json.loads((ROOT / "tests" / "fixtures" / "bf16_header.json").read_text())
        tensors = {k: tuple(v[1]) for k, v in fx["tensors"].items() if k != "tokenizer.qwen_json"}
        tc = _make_config("qwen35_4b", {})
        ops = comfy.ops.manual_cast
        roots = {"core": CoreRoot(tc, ops, torch.bfloat16, "meta"),
                 "vision": VisionRoot({**QWEN35_VISION_DEFAULTS, "out_hidden_size": tc.hidden_size}, ops, torch.bfloat16, "meta"),
                 "codec": Codec(ops, torch.bfloat16, "meta", shared_trunk=fx["metadata"]["source_decoder_shares_trunk"] == "true")}
        covered = set()
        for name, root in roots.items():
            want = {k: s for k, s in tensors.items() if k.startswith(ROOT_PREFIXES[name])}
            have = {k: tuple(v.shape) for k, v in root.state_dict().items()}
            have.pop("clip_text.text_projection.weight", None)
            self.assertEqual(sorted(set(want) - set(have)), [], f"{name}: checkpoint tensors without a module")
            self.assertEqual(sorted(set(have) - set(want)), [], f"{name}: module tensors missing from the checkpoint")
            for k in want:
                self.assertEqual(have[k], want[k], k)
            covered |= set(want)
        self.assertEqual(covered, set(tensors))


@unittest.skipUnless(HAVE_COMFY, "ComfyUI is not importable")
class QuantizedLayers(unittest.TestCase):
    def _linear(self, fields, n, k):
        import comfy.ops
        import comfy.utils
        sd = {f"lin.{f}": v for f, v in fields.items()}
        ops = comfy.ops.mixed_precision_ops(comfy.utils.detect_layer_quantization(sd, "") or {}, torch.bfloat16)
        m = torch.nn.Module()
        m.lin = ops.Linear(k, n, bias=False, dtype=torch.bfloat16)
        m.load_state_dict(sd, strict=False, assign=True)
        return m.lin

    def test_int8_and_w4a8_load_natively_and_compute(self):
        Q = _script()
        g = torch.Generator().manual_seed(5)
        w, x = torch.randn(64, 512, generator=g) * 0.05, torch.randn(4, 512, generator=g)
        ref = x @ w.t()
        for fn, tol in ((Q.quant_int8, 0.03), (Q.quant_w4a8, 0.2)):
            lin = self._linear(fn(w, "pure"), 64, 512)
            with torch.no_grad():
                out = lin(x.bfloat16()).float()
            rel = ((out - ref).norm() / ref.norm()).item()
            self.assertLess(rel, tol, f"{fn.__name__}: relative error {rel:.3f}")

    def test_weight_only_layers_multiply_in_the_compute_dtype(self):
        """full_precision_matrix_mult: ComfyUI keeps the int8/int4 weight and multiplies x by its dequantization"""
        import json as _json
        Q = _script()
        g = torch.Generator().manual_seed(11)
        w, x = torch.randn(64, 512, generator=g) * 0.05, torch.randn(4, 512, generator=g).bfloat16()
        for fn, kind in ((Q.quant_int8, "int8"), (Q.quant_w4a8, "w4a8")):
            fields = fn(w, "pure")
            fields["comfy_quant"] = Q.json_u8(Q.quant_conf(kind, weight_only=True))
            self.assertTrue(_json.loads(bytes(fields["comfy_quant"].tolist()))["full_precision_matrix_mult"])
            lin = self._linear(fields, 64, 512)
            self.assertTrue(lin._full_precision_mm, kind)
            with torch.no_grad():
                out = lin(x)
                ref = torch.nn.functional.linear(x, lin.weight.dequantize().to(torch.bfloat16))
            self.assertEqual((out.float() - ref.float()).abs().max().item(), 0.0, kind)
            self.assertFalse(self._linear(fn(w, "pure"), 64, 512)._full_precision_mm, kind)

    def test_recorded_error_uses_the_native_dequantization(self):
        Q = _script()
        w = torch.randn(32, 512, generator=torch.Generator().manual_seed(8)) * 0.05
        for fn, kind in ((Q.quant_int8, "int8"), (Q.quant_w4a8, "w4a8")):
            fields = fn(w, "pure")
            native = self._linear(fields, 32, 512).weight.dequantize().float()
            mine = (Q.dequant_rotated(fields, kind).view(32, 2, 256) @ Q.hadamard(256, "cpu")).reshape(32, 512)
            self.assertLess((native - mine).abs().max().item(), 1e-3, kind)
            errors = {}
            g = Q._QuantGroup(lambda: w, kind, torch.device("cpu"), "pure", "x.weight", errors)
            g.get("weight")
            self.assertAlmostEqual(errors["x.weight"], ((native - w).norm() / w.norm()).item(), places=2)

    def test_int8_convrot_embedding_gathers_rows(self):
        import comfy.ops
        import comfy.utils
        Q = _script()
        w = torch.randn(40, 512, generator=torch.Generator().manual_seed(6)) * 0.05
        sd = {f"emb.{f}": v for f, v in Q.quant_int8(w, "pure").items()}
        ops = comfy.ops.mixed_precision_ops(comfy.utils.detect_layer_quantization(sd, "") or {}, torch.bfloat16)
        m = torch.nn.Module()
        m.emb = ops.Embedding(40, 512, dtype=torch.bfloat16)
        m.load_state_dict(sd, strict=False, assign=True)
        ids = torch.tensor([[3, 17, 39, 0]])
        with torch.no_grad():
            out = m.emb(ids, out_dtype=torch.float32)
        ref = w[ids]
        self.assertLess(((out - ref).norm() / ref.norm()).item(), 0.03)

    def test_sweep_tags_selection_and_weight_only(self):
        Q = _script()
        SW = importlib.util.module_from_spec(importlib.util.spec_from_file_location("sweep_jeveration",
                                                                                   ROOT / "scripts" / "sweep_jeveration.py"))
        SW.__spec__.loader.exec_module(SW)
        t = SW.weight_tags(Q, "lm.model.layers.11.self_attn.q_proj.weight", "w4a8_convrot")
        self.assertEqual(t, {"lm", "int8", "lm.attn", "lm.L08-15"})
        t = SW.weight_tags(Q, "lm.model.layers.29.mlp.up_proj.weight", "w4a8_convrot")
        self.assertEqual(t, {"lm", "w4a8", "lm.mlp", "lm.L24-31"})
        self.assertIsNone(SW.weight_tags(Q, "lm.model.norm.weight", "int8_convrot"))
        self.assertEqual(SW.weight_tags(Q, "lm.visual.blocks.0.attn.qkv.weight", "int8_convrot"), {"vision", "int8"})
        pick = lambda c, tags: SW.selector(c)[0](tags)                       # noqa: E731
        self.assertTrue(pick("all", {"vision"}) and not pick("none", {"lm"}))
        self.assertTrue(pick("all-vision", {"lm"}) and not pick("all-vision", {"vision", "int8"}))
        self.assertTrue(pick("lm.attn:w", {"lm", "lm.attn"}) and SW.selector("lm.attn:w")[1])
        w = torch.randn(32, 512, generator=torch.Generator().manual_seed(4)) * 0.05
        base = {"x.weight": w.bfloat16(), "y.bias": torch.zeros(3)}
        qc = {"x.weight": ({"lm"}, "int8", Q.quant_int8(w, "pure"))}
        sd, n = SW.compose(Q, base, qc, lambda tags: True, weight_only=True)
        native = self._linear(Q.quant_int8(w, "pure"), 32, 512).weight.dequantize().float()
        self.assertEqual(n, 1)
        self.assertLess((sd["x.weight"].float() - native).abs().max().item(), 2e-3)
        sd, _ = SW.compose(Q, base, qc, lambda tags: True, weight_only=False)
        self.assertEqual(set(sd), {"x.weight", "x.weight_scale", "x.comfy_quant", "y.bias"})
        self.assertEqual(sd["x.weight"].dtype, torch.int8)
        self.assertEqual(base["x.weight"].dtype, torch.bfloat16)          # the base dict is left alone

    def test_variant_policy(self):
        Q = _script()
        k = Q.quant_kind
        self.assertIsNone(k("lm.model.layers.5.mlp.down_proj.weight", "bf16"))
        self.assertEqual(k("lm.model.layers.5.mlp.down_proj.weight", "w4a8_convrot"), ("lm", "w4a8"))
        self.assertEqual(k("lm.model.layers.30.mlp.down_proj.weight", "w4a8_convrot"), ("lm", "int8"))
        self.assertEqual(k("lm.model.layers.3.self_attn.q_proj.weight", "w4a8_convrot"), ("lm", "int8"))
        self.assertEqual(k("lm.model.layers.4.linear_attn.in_proj_z.weight", "w4a8_convrot"), ("lm", "w4a8"))
        self.assertIsNone(k("lm.model.layers.4.linear_attn.in_proj_a.weight", "w4a8_convrot"))
        self.assertEqual(k("lm.model.embed_tokens.weight", "int8_convrot"), ("embed", "int8"))
        self.assertEqual(k("jev.head.blocks.2.mlp.0.weight", "w4a8_convrot"), ("head", "int8"))
        self.assertIsNone(k("jev.head.blocks.2.ada.weight", "w4a8_convrot"))
        self.assertIsNone(k("jev.code_wide.weight", "int8_convrot"))
        self.assertEqual(k("source_decoder.transformer.3.attn.in_proj.weight", "int8_convrot"), ("decoder", "int8"))
        self.assertIsNone(k("decoder.ffn.conv.weight", "int8_convrot"))
        self.assertIsNone(k("clip_text.text_model.encoder.layers.0.mlp.fc1.weight", "int8_convrot", keep=("clip_text",)))
        # every quantized weight of the real layout takes ConvRot 256
        fx = json.loads((ROOT / "tests" / "fixtures" / "bf16_header.json").read_text())["tensors"]
        for name, (_, shape) in fx.items():
            if Q.quant_kind(name, "w4a8_convrot"):
                self.assertEqual(shape[1] % 256, 0, name)


class Hygiene(unittest.TestCase):
    def test_runtime_leaves_memory_to_comfyui(self):
        """no manual device moves of modules, cache flushes or no_grad wrappers in the runtime"""
        bad = re.compile(r"empty_cache|mem_get_info|\.cuda\(\)|torch\.no_grad|inference_mode|\bmodel\.to\(|\broot\.to\(")
        for f in (ROOT / "jeveration").glob("*.py"):
            for i, line in enumerate(f.read_text().splitlines(), 1):
                self.assertIsNone(bad.search(line), f"{f.name}:{i}: {line.strip()}")


if __name__ == "__main__":
    unittest.main()
