#!/usr/bin/env python3
"""Compare two directories of little-endian int32 semantic sequences (*.i32).

Usage: python3 tests/compare_semantics.py REF_DIR NEW_DIR [--targets-only]

Each sequence must be non-empty, little-endian int32, end with EOS id 1024,
and every earlier id must be in 0..1023. Every file in either directory is
checked; nothing is skipped. Exit status is 0 only when the directories contain
the same stems, every file is valid, and every sequence matches exactly.
"""
import argparse
import struct
import sys
from pathlib import Path

EOS = 1024
MAX_TOKEN = 1023


class SemanticsError(ValueError):
    pass


def read_semantics(path):
    data = path.read_bytes()
    if len(data) % 4 != 0:
        raise SemanticsError(f"size {len(data)} is not a multiple of 4")
    if not data:
        raise SemanticsError("empty sequence (no EOS)")
    ids = [v for (v,) in struct.iter_unpack("<i", data)]
    if ids[-1] != EOS:
        raise SemanticsError(f"last id {ids[-1]} != {EOS} (EOS)")
    for i, v in enumerate(ids[:-1]):
        if v < 0 or v > MAX_TOKEN:
            raise SemanticsError(f"id[{i}]={v} outside 0..{MAX_TOKEN}")
    return ids


def first_diff(ref, new):
    """Return (index, ref_token, new_token, common_prefix), or None if equal."""
    n = min(len(ref), len(new))
    for i in range(n):
        if ref[i] != new[i]:
            return i, ref[i], new[i], i
    if len(ref) != len(new):
        r = ref[n] if n < len(ref) else None
        w = new[n] if n < len(new) else None
        return n, r, w, n
    return None


def _load_dir(directory, label, errors):
    present = set()
    data = {}
    if not directory.is_dir():
        errors.append(f"{label} {directory}: not a directory")
        return present, data
    paths = sorted(directory.glob("*.i32"))
    if not paths:
        errors.append(f"{label} {directory}: no *.i32 files (empty set)")
    for path in paths:
        stem = path.stem
        present.add(stem)
        if not path.is_file():
            errors.append(f"{label} {path}: not a regular file")
            continue
        try:
            data[stem] = read_semantics(path)
        except (OSError, SemanticsError) as exc:
            errors.append(f"{label} {path}: {exc}")
    return present, data


def compare_dirs(ref_dir, new_dir, targets_only=False):
    ref_dir, new_dir = Path(ref_dir), Path(new_dir)
    errors = []
    ref_present, ref_data = _load_dir(ref_dir, "REF", errors)
    new_present, new_data = _load_dir(new_dir, "NEW", errors)

    stems = sorted(ref_present | new_present)
    if targets_only:
        if "0" not in ref_data or ref_data["0"] != new_data.get("0"):
            errors.append("missing or different reference sequence 0.i32")
        stems = [stem for stem in stems if stem != "0"]
    exact = 0
    prefix_total = 0
    teacher_tokens = 0

    for stem in stems:
        in_ref = stem in ref_present
        in_new = stem in new_present
        if not in_ref:
            errors.append(f"stem {stem}: missing in REF_DIR {ref_dir}")
        if not in_new:
            errors.append(f"stem {stem}: missing in NEW_DIR {new_dir}")
        ref_ids = ref_data.get(stem)
        new_ids = new_data.get(stem)
        if ref_ids is not None:
            teacher_tokens += len(ref_ids)
        if not (in_ref and in_new and ref_ids is not None and new_ids is not None):
            continue

        diff = first_diff(ref_ids, new_ids)
        if diff is None:
            prefix = len(ref_ids)
            prefix_total += prefix
            exact += 1
            print(f"EXACT {stem}: len_ref={len(ref_ids)} len_new={len(new_ids)} prefix={prefix}")
        else:
            idx, rtok, ntok, prefix = diff
            prefix_total += prefix
            rs = "-" if rtok is None else str(rtok)
            ns = "-" if ntok is None else str(ntok)
            print(
                f"DIFF {stem}: first_diff={idx} ref_tok={rs} new_tok={ns} "
                f"len_ref={len(ref_ids)} len_new={len(new_ids)} prefix={prefix}"
            )

    for msg in errors:
        print(f"ERROR: {msg}", file=sys.stderr)

    total = len(stems)
    ratio = prefix_total / teacher_tokens if teacher_tokens else 0.0
    print(
        f"summary: exact={exact}/{total} prefix_tokens={prefix_total} "
        f"teacher_tokens={teacher_tokens} prefix_ratio={ratio:.6f}"
    )
    return 0 if (not errors and total > 0 and exact == total) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare *.i32 semantic sequence directories including EOS."
    )
    parser.add_argument("ref_dir", type=Path)
    parser.add_argument("new_dir", type=Path)
    parser.add_argument("--targets-only", action="store_true",
                        help="require an identical reference row 0 but exclude it from the scores")
    args = parser.parse_args(argv)
    return compare_dirs(args.ref_dir, args.new_dir, args.targets_only)


if __name__ == "__main__":
    raise SystemExit(main())
