"""Regression tests for tagged S2 bundles and the reference conditioning pipeline."""
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
HAS_EXPORT = all(importlib.util.find_spec(name) for name in ("numpy", "torch", "gguf"))


@unittest.skipUnless(HAS_EXPORT, "requires the GGUF export environment")
class V2ImportTests(unittest.TestCase):
    def test_tagged_release_and_training_config(self):
        import torch
        from export_gguf.gsv_checkpoint import load_checkpoint
        root = ROOT / ".tmp"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "model.pth"
            for namespace in ("utils", "GPT_SoVITS.utils"):
                module = types.ModuleType(namespace)
                module.HParams = type("HParams", (), {"__module__": namespace})
                cfg = module.HParams()
                cfg.sr = 32000
                package = types.ModuleType("GPT_SoVITS")
                package.utils = module
                with mock.patch.dict(sys.modules, {namespace: module, "GPT_SoVITS": package}):
                    torch.save({"config": cfg, "weight": torch.arange(3)}, path)
                payload = path.read_bytes()[2:]
                for tag in (b"PK", b"01", b"05", b"06"):
                    with self.subTest(namespace=namespace, tag=tag):
                        path.write_bytes(tag + payload)
                        ckpt = load_checkpoint(path)
                        self.assertEqual(ckpt["config"]["sr"], 32000)
                        self.assertEqual(ckpt["weight"].tolist(), [0,1,2])

    def test_proplus_version_follows_upsampling_and_projection_shapes(self):
        import torch
        from export_gguf.convert_v2sovits import detect_version, keep_f32
        def tensor(*dims):
            return torch.empty(*dims, device="meta")
        weights = {"dec.ups.0.weight_v": tensor(512,256,16), "flow.flows.0.pre.weight": tensor(192,96,1)}
        self.assertEqual(detect_version(weights), "v2")
        self.assertTrue(keep_f32("dec.ups.0.weight_g", 3))
        self.assertFalse(keep_f32("dec.ups.0.weight_v", 3))
        weights.update({"sv_emb.weight": tensor(1024,20480), "ge_to512.weight": tensor(512,1024),
                        "prelu.weight": tensor(1024), "ref_enc.fc.fc.weight": tensor(1024,128)})
        self.assertEqual(detect_version(weights), "v2pro")
        weights["dec.ups.0.weight_v"] = tensor(768,384,20)
        self.assertEqual(detect_version(weights), "v2proplus")
        with self.assertRaises(SystemExit):
            detect_version(weights, "v2")
        weights["sv_emb.weight"] = tensor(512,20480)
        with self.assertRaises(SystemExit):
            detect_version(weights)

    @unittest.skipUnless(importlib.util.find_spec("soundfile"), "requires soundfile")
    def test_speaker_resample_matches_engine_sinc(self):
        import numpy as np
        from prepare_v2_speaker import resample
        audio = np.random.default_rng(13).normal(size=1027).astype(np.float32)
        for source, target in [(32000,16000),(44100,32000),(16000,32000),(32000,32000)]:
            actual = resample(audio, source, target)
            expected = []
            if source == target:
                np.testing.assert_array_equal(actual, audio)
                continue
            cutoff = .99 * min(1., target/source)
            width = 6 / cutoff
            for i in range(len(audio)*target//source):
                t = i * source / target
                z = 0.
                for n in range(max(0, math.ceil(t-width)), min(len(audio), math.floor(t+width)+1)):
                    u = t-n
                    a = math.pi * cutoff * u
                    sinc = math.sin(a)/a if a else 1.
                    z += float(audio[n])*cutoff*sinc*.5*(1+math.cos(math.pi*u/width))
                expected.append(z)
            np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)


if __name__ == "__main__":
    unittest.main()
