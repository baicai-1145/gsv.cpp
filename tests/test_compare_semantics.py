import contextlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_semantics as cs

TMP_ROOT = Path(__file__).resolve().parents[1] / ".tmp"


def write_seq(directory, stem, ids):
    (directory / (stem + ".i32")).write_bytes(struct.pack(f"<{len(ids)}i", *ids))


def run_tool(ref, new, *options):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cs.main([str(ref), str(new), *options])
    return rc, out.getvalue(), err.getvalue()


class CompareSemanticsTest(unittest.TestCase):
    def setUp(self):
        TMP_ROOT.mkdir(exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(prefix="compare_semantics_", dir=TMP_ROOT)
        base = Path(self._tmp.name)
        self.ref = base / "ref"
        self.new = base / "new"
        self.ref.mkdir()
        self.new.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_exact_mismatch_and_eos(self):
        write_seq(self.ref, "a", [1, 2, 1024])
        write_seq(self.new, "a", [1, 2, 1024])
        write_seq(self.ref, "b", [5, 6, 1024])
        write_seq(self.new, "b", [5, 7, 1024])
        write_seq(self.ref, "c", [1, 2, 1024])
        write_seq(self.new, "c", [1, 2, 3, 1024])

        rc, out, err = run_tool(self.ref, self.new)
        self.assertEqual(rc, 1)
        self.assertIn("EXACT a: len_ref=3 len_new=3 prefix=3", out)
        self.assertIn(
            "DIFF b: first_diff=1 ref_tok=6 new_tok=7 len_ref=3 len_new=3 prefix=1", out
        )
        self.assertIn(
            "DIFF c: first_diff=2 ref_tok=1024 new_tok=3 len_ref=3 len_new=4 prefix=2", out
        )
        self.assertIn("exact=1/3", out)
        self.assertIn("prefix_tokens=6", out)
        self.assertIn("teacher_tokens=9", out)
        self.assertIn("prefix_ratio=0.666667", out)
        self.assertEqual(err, "")

    def test_all_exact_exits_zero(self):
        for stem, ids in (("x", [0, 1023, 1024]), ("y", [7, 1024])):
            write_seq(self.ref, stem, ids)
            write_seq(self.new, stem, ids)
        rc, out, _ = run_tool(self.ref, self.new)
        self.assertEqual(rc, 0)
        self.assertIn("exact=2/2", out)
        self.assertIn("prefix_ratio=1.000000", out)

    def test_missing_and_extra_files_are_errors(self):
        write_seq(self.ref, "only_ref", [1, 1024])
        write_seq(self.new, "only_new", [1, 1024])
        rc, _, err = run_tool(self.ref, self.new)
        self.assertNotEqual(rc, 0)
        self.assertIn("only_ref: missing in NEW_DIR", err)
        self.assertIn("only_new: missing in REF_DIR", err)

    def test_blind_targets_check_but_do_not_count_the_reference(self):
        for directory in (self.ref, self.new):
            write_seq(directory, "0", [1, 2, 1024])
            write_seq(directory, "1", [3, 1024])
        rc, out, _ = run_tool(self.ref, self.new, "--targets-only")
        self.assertEqual(rc, 0)
        self.assertIn("exact=1/1 prefix_tokens=2 teacher_tokens=2", out)
        write_seq(self.new, "0", [2, 1024])
        rc, _, err = run_tool(self.ref, self.new, "--targets-only")
        self.assertEqual(rc, 1)
        self.assertIn("reference", err)

    def test_invalid_files_reported_without_skipping(self):
        write_seq(self.new, "badsize", [1, 1024])
        write_seq(self.new, "noeos", [1, 1024])
        write_seq(self.new, "earlyeos", [1, 1024])
        write_seq(self.new, "negative", [1, 1024])
        write_seq(self.new, "empty", [1, 1024])
        (self.ref / "badsize.i32").write_bytes(b"\x01\x02\x03")
        write_seq(self.ref, "noeos", [1, 2])
        write_seq(self.ref, "earlyeos", [1, 1024, 1024])
        write_seq(self.ref, "negative", [-1, 1024])
        (self.ref / "empty.i32").write_bytes(b"")

        rc, _, err = run_tool(self.ref, self.new)
        self.assertNotEqual(rc, 0)
        for stem in ("badsize", "noeos", "earlyeos", "negative", "empty"):
            self.assertIn(stem, err)

    def test_empty_directory_is_error(self):
        rc, out, err = run_tool(self.ref, self.new)
        self.assertNotEqual(rc, 0)
        self.assertIn("empty set", err)
        self.assertIn("exact=0/0", out)


if __name__ == "__main__":
    unittest.main()
