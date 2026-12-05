#!/usr/bin/env python3
"""The Clipstral model's module (clipstral_model.py) against the published checkpoint's own list: every tensor it declares
is there under that name and in that shape, every one but the video encoder's is read, and its constants are those of the
published configuration. CI has no torch, so the module is read here with a torch that computes nothing and remembers
names and shapes; its arithmetic is proved on a box, against vectors the published code wrote (install-clipstral.sh)."""
import importlib.util
import json
import pathlib
import sys
import types
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
PUBLISHED = json.loads((REPO / "tests/fixtures/clipstral-tensors.json").read_text())
CONFIG = PUBLISHED["config"]


class Tensor:
    def __init__(self, *shape):
        self.shape = list(shape)


class Module:
    def __init__(self):
        pass

    def tensors(self, at=""):
        for k, v in vars(self).items():
            if isinstance(v, Tensor):
                yield at + k, v.shape
            elif isinstance(v, Module):
                yield from v.tensors(f"{at}{k}.")


class Linear(Module):
    def __init__(self, width, out, bias=True):
        self.weight = Tensor(out, width)
        if bias:
            self.bias = Tensor(out)


class Conv2d(Module):
    def __init__(self, width, out, kernel, stride, bias=True):
        self.weight = Tensor(out, width, kernel, kernel)
        self.stride = stride
        if bias:
            self.bias = Tensor(out)


class ModuleList(Module):
    def __init__(self, some):
        for i, m in enumerate(some):
            setattr(self, str(i), m)


def a_torch():
    nn = types.ModuleType("torch.nn")
    nn.Module, nn.Linear, nn.Conv2d, nn.ModuleList = Module, Linear, Conv2d, ModuleList
    nn.Embedding = lambda n, width: Linear(width, n, bias=False)
    nn.Parameter = lambda t: t
    nn.functional = types.ModuleType("torch.nn.functional")
    nn.functional.linear = lambda x, weight: (x, weight, dict(vars(torch.backends.mkldnn.matmul)), dict(vars(torch.backends.mkldnn.conv)))
    torch = types.ModuleType("torch")
    torch.nn, torch.float32, torch.ones = nn, "float32", lambda *shape: Tensor(*shape)
    torch.inference_mode = lambda: (lambda f: f)
    torch.backends = types.SimpleNamespace(mkldnn=types.SimpleNamespace(matmul=types.SimpleNamespace(fp32_precision="ieee"),
                                                                        conv=types.SimpleNamespace(fp32_precision="ieee")))
    return {"torch": torch, "torch.nn": nn, "torch.nn.functional": nn.functional}


def the_module():
    """Both modules, the layers the models share (cpu_layers.py) first, on the stand-ins of torch."""
    stand_ins = a_torch()
    was = {k: sys.modules.get(k) for k in (*stand_ins, "cpu_layers")}
    sys.modules.update(stand_ins)
    try:
        for name in ("cpu_layers", "clipstral_model"):
            spec = importlib.util.spec_from_file_location(name + "_read", REPO / f"{name}.py")
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            if name == "cpu_layers":
                sys.modules[name] = layers = m
        return m, layers
    finally:
        for k, v in was.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


M, L = the_module()


class TheWeightsItReads(unittest.TestCase):
    def test_each_tensor_by_its_name_and_its_shape(self):
        mine = dict(M.Clipstral().tensors())
        theirs = {k: v for k, v in PUBLISHED["tensors"].items() if not k.startswith("temporal_encoder.") and k != "logit_scale"}
        self.assertEqual(sorted(set(mine) - set(theirs)), [], "declared here, not in the checkpoint")
        self.assertEqual(sorted(set(theirs) - set(mine)), [], "in the checkpoint, not read here")
        self.assertEqual({k: v for k, v in mine.items() if v != theirs[k]}, {})
        # what is left unread is the encoder of videos, and the scale of the loss the model was trained with
        self.assertEqual(len(PUBLISHED["tensors"]) - len(theirs), 1 + sum(k.startswith("temporal_encoder.") for k in PUBLISHED["tensors"]))

    def test_the_products_alone_are_on_the_bf16_instructions(self):
        """Each matrix product takes the precision asked for and gives it back, and the first convolution is none of them: on
        the bf16 instructions too, as oneDNN's own switch put it, it moved the images' vectors (measured on 2026-12-01)."""
        mkldnn = M.torch.backends.mkldnn
        for asked in ("bf16", "ieee"):
            with self.subTest(asked):
                L.MATMUL = asked
                self.addCleanup(setattr, L, "MATMUL", "ieee")
                layer = M.Linear(3, 2, bias=False)
                x, weight, matmul, conv = layer.forward("x")
                self.assertEqual((x, weight.shape, matmul, conv), ("x", [2, 3], {"fp32_precision": asked}, {"fp32_precision": "ieee"}))
                self.assertEqual(mkldnn.matmul.fp32_precision, "ieee", "given back")
        M.F.linear, was = mock.Mock(side_effect=RuntimeError), M.F.linear
        self.addCleanup(setattr, M.F, "linear", was)
        L.MATMUL = "bf16"
        with self.assertRaises(RuntimeError):
            layer.forward("x")
        self.assertEqual(mkldnn.matmul.fp32_precision, "ieee", "given back when it failed")
        tower = M.VisionTower()
        self.assertIsInstance(tower.patch_conv, Conv2d)
        self.assertFalse(isinstance(tower.patch_conv, M.Linear))
        plain = []

        def walk(m, at=""):
            for k, v in vars(m).items():
                if isinstance(v, Linear) and not isinstance(v, M.Linear):
                    plain.append(at + k)
                if isinstance(v, Module):
                    walk(v, f"{at}{k}.")
        walk(M.Clipstral())
        self.assertEqual(plain, ["text_model.embed_tokens"], "every product goes through it, and the table of tokens is none")

    def test_the_server_sets_it_as_the_unit_says(self):
        text = (REPO / "vectors_server.py").read_text()
        self.assertIn('cpu_layers.MATMUL = {"bf16": "bf16", "fp32": "ieee"}[products]', text)
        text += (REPO / "clipstral-server.py").read_text()
        self.assertNotIn("DNNL_DEFAULT_FPMATH_MODE", text + (REPO / "qwen38-clipstral.service.template").read_text())

    def test_its_constants_are_the_configuration_s(self):
        for ours, name in (("vocab", "vocab_size"), ("width", "dim"), ("layers", "num_hidden_layers"), ("heads", "num_attention_heads"),
                           ("ffn", "intermediate_size"), ("theta", "rope_theta"), ("eps", "norm_eps")):
            self.assertEqual(M.TEXT[ours], CONFIG["text_" + name], ours)
            if ours != "vocab":
                self.assertEqual(M.VISION[ours], CONFIG["vision_" + name], ours)
        self.assertEqual((M.HEAD, M.HEAD), (CONFIG["text_head_dim"], CONFIG["vision_head_dim"]))
        self.assertEqual((M.TEXT["heads"] * M.HEAD, M.VISION["heads"] * M.HEAD), (M.TEXT["width"], M.VISION["width"]))
        self.assertEqual((M.DIM, M.PATCH, M.GRID, M.EOS), (CONFIG["projection_dim"], CONFIG["patch_size"],
                                                           CONFIG["patch_size"] * CONFIG["spatial_merge_size"], CONFIG["eos_token_id"]))
        self.assertIs(CONFIG["ln_pre"], True, "the norm before the first layer of the vision tower, which the module has")

    def test_an_image_s_sides_are_the_processor_s(self):
        self.assertEqual(PUBLISHED["preprocessor"], {"size": 448, "transform": "keep_ratio", "use_cv2_resize": True})
        for (w, h), want in (((640, 480), (448, 336)), ((300, 900), (168, 448)), ((448, 448), (448, 448)), ((200, 900), (112, 448)),
                             ((200, 120), (448, 280)), ((449, 500), (420, 448)), ((97, 1021), (56, 448)), ((1, 1), (448, 448)),
                             ((1, 5000), (28, 448))):
            with self.subTest((w, h)):
                self.assertEqual(M.sides(w, h), want)
                # the larger side at 448, each a multiple of 28, at least one

    def test_no_code_of_the_repository_s_is_named(self):
        text = (REPO / "clipstral_model.py").read_text()
        for word in ("trust_remote_code", "AutoModel", "transformers", "cv2"):
            self.assertNotIn(f"import {word}", text)
            self.assertNotIn(f"{word}(", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
