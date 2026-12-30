import sys
import unittest
import io
import json
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gsv_narrate as narrate


class NarrationTests(unittest.TestCase):
    def test_baseline_disables_inherited_decoder_optimizations(self):
        inherited = {"GSV_V2_CPU": "1", "GSV_FAST_PREFILL": "1", "GSV_KV8": "1",
                     "GSV_V2_FILTERS": "q8", "GSV_ENCP_FFN": "1", "GSV_V2_TAIL": "test.gguf"}
        env = narrate.worker_environment(inherited, baseline=True)
        self.assertTrue(inherited.keys().isdisjoint(env))
        self.assertEqual(env["GSV_LOW_RAM"], "1")
        self.assertEqual(inherited["GSV_V2_FILTERS"], "q8")

    def test_acceleration_options_are_local_to_worker(self):
        inherited = {"GSV_FAST_PREFILL": "0", "GSV_V2_FILTERS": "bf16"}
        env = narrate.worker_environment(inherited, filters="mixed", mixed_ffn=True,
                                         decoder_tail=Path("test.gguf"))
        self.assertEqual(env["GSV_V2_TAIL"], str(Path("test.gguf").resolve()))
        self.assertEqual(env["GSV_V2_FILTERS"], "mixed")
        self.assertEqual(env["GSV_ENCP_FFN"], "1")
        self.assertEqual(env["GSV_FAST_PREFILL"], "0")
        self.assertEqual(inherited["GSV_V2_FILTERS"], "bf16")
        self.assertNotIn("GSV_V2_TAIL", narrate.worker_environment({}))

    def test_long_lines_split_at_sentence_boundaries_in_original_order(self):
        lines = ["王先生回家了。他关上门，看了一眼钟。", "", "雨停了。", "走" * 25]
        chunks = list(narrate.segments(lines, 12))
        self.assertEqual(chunks[:3], ["王先生回家了。", "他关上门，看了一眼钟。", "雨停了。"])
        self.assertEqual("".join(chunks), "".join(lines))
        self.assertTrue(all(0 < len(s) <= 12 for s in chunks))

    def test_prepare_keeps_the_prompt_separate_and_rejects_bad_alignment(self):
        def frontend(text, lang):
            return dict(phones=[1] * len(text), word2ph=[1] * len(text), bert_ids=[1] * (len(text) + 2))
        lines = ["今天下雪了。", "走吧。"]
        rows = io.StringIO()
        self.assertEqual(narrate.prepare("清晨。", lines, 96, rows, frontend), (2, 7))
        data = [json.loads(line) for line in rows.getvalue().splitlines()]
        self.assertEqual([len(x["phones"]) for x in data], [3, 6, 3])
        with self.assertRaisesRegex(ValueError, "alignment"):
            narrate.prepare("坏", lines, 96, rows, lambda s, lang: dict(frontend(s, lang), word2ph=[0]))
        with self.assertRaisesRegex(ValueError, "empty"):
            narrate.prepare("清晨。", ["   "], 96, rows, frontend)

    def test_end_unpunctuated_prompt_before_target_phones(self):
        texts = []
        def frontend(text, lang):
            texts.append(text)
            return dict(phones=[1], word2ph=[1], bert_ids=[1, 1, 1])
        for ref in ("清晨", "清晨。", "走吧！", "来了……", "这里，"):
            narrate.prepare(ref, ["目标。"], 96, io.StringIO(), frontend)
        self.assertEqual(texts[::2], ["清晨。", "清晨。", "走吧！", "来了……", "这里，"])
        self.assertEqual(texts[1::2], ["目标。"] * 5)

    def test_force_still_protects_implicit_voice_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models = root / "models"
            models.mkdir()
            wav = root / "ref.wav"
            for dest in (models / "gsv-v2sovits.gguf", models / "gsv-ar-v2-q8.gguf",
                         models / "gsv-bert-f16.gguf", root / "ref.wav.sv.f32"):
                with self.subTest(dest=dest.name):
                    dest.write_bytes(b"voice")
                    args = SimpleNamespace(engine=Path(__file__), input=root / "text", models=models,
                                           output=dest, force=True, threads=1, ref_wav=wav, bert_file=None,
                                           ref_text_file=None, decoder_tail=None)
                    with self.assertRaisesRegex(ValueError, "output"):
                        narrate.run(args)
                    self.assertEqual(dest.read_bytes(), b"voice")

    def test_truncated_wave_never_replaces_the_destination(self):
        root = Path(__file__).resolve().parents[1] / ".tmp"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as work:
            path = Path(work) / "new.wav"
            dest = Path(work) / "original.wav"
            dest.write_bytes(b"original")
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 32000, 0, "NONE", ""))
                stream.writeframes(bytes(2560))
            self.assertEqual(narrate.verify_wave(path), 0.04)
            path.write_bytes(path.read_bytes()[:-2])
            with self.assertRaises(ValueError):
                narrate.publish(path, dest, force=True)
            self.assertEqual(dest.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
