import sys
import tempfile
import unittest
from pathlib import Path

try:
    import gguf
    import torch
except ImportError as exc:
    raise unittest.SkipTest("requires torch and gguf") from exc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/export_gguf"))
import convert_v2_tail as tail


def checkpoint():
    cfg = dict(dim=48, base=64, rank=96, cut=33, dils=(1, 3, 5), act="lrelu", ridge=.014)
    weights = {
        "cent": torch.zeros(1, 128, 1, 1),
        "scale": torch.ones(1, 128, 1, 1),
        "temp": torch.tensor(0.),
        "dc": torch.tensor(.08),
        "basis": 2*torch.eye(4),
        "key.weight": torch.zeros(96, 144, 1, 1),
    }
    for name in ["start", *(f"blocks.{i}.conv{j}" for i in range(3) for j in (1, 2)), "end"]:
        n, m = (128 if name == "start" else 48), (4 if name == "end" else 48)
        weights[name + ".weight"] = torch.zeros(m, n, 1, 3)
        weights[name + ".bias"] = torch.ones(m)
    return dict(cfg=cfg, ema=weights, probe=torch.zeros(4, 32, 6144))


class TailExportTests(unittest.TestCase):
    def test_inference_layout(self):
        state = checkpoint()
        state["probe"][2, 1, 5] = .125
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "tail.gguf"
            tail.export(state, dst)
            reader = gguf.GGUFReader(dst)
            tensors = {t.name: t.data for t in reader.tensors}
            self.assertEqual(len(tensors), 21)
            self.assertEqual(tensors["tail.layer0.weight"].shape, (48, 128, 3))
            self.assertEqual(tensors["tail.projection"].shape, (96, 144))
            self.assertEqual(tensors["tail.probe"][1, 2*6144 + 5], .125)
            self.assertEqual(tensors["tail.out.bias"].tolist(), [2.]*4)

    def test_invalid_inputs_do_not_create_output(self):
        cases = [
            ("cfg", "base", 80), ("cfg", "dils", (1, 3)), ("cfg", "cut", 31),
            ("cfg", "rank", 32), ("cfg", "ridge", float("nan")),
            ("ema", "dc", torch.tensor(0.)), ("ema", "scale", torch.zeros(1, 128, 1, 1)),
            ("ema", "temp", torch.tensor(1000.)), ("ema", "start.bias", torch.ones(64)),
            ("ema", "end.bias", torch.full((4,), float("nan"))),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "tail.gguf"
            for group, key, bad in cases:
                state = checkpoint()
                state[group][key] = bad
                with self.subTest(key=key), self.assertRaises(ValueError):
                    tail.export(state, dst)
                self.assertFalse(dst.exists())
            state = checkpoint()
            state["probe"] = state["probe"][:2]
            with self.assertRaises(ValueError):
                tail.export(state, dst)
            self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
