"""Fit the smallest linear-head update matching a small in-domain vocabulary.

Use semantic_probe --features on the intended inference CPU. The model learns
from BERT features only. Calibration is specific to these contexts and weights.
"""
import argparse
from pathlib import Path

import gguf
import numpy as np


def fit(x, y, w, bias):
    if not 0 < len(x) == len(y) <= x.shape[1]:
        raise ValueError("use 1..hidden_size aligned contextual tokens")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite calibration pair")
    x = x.astype(np.float64)
    residual = y.astype(np.float64) - bias - x @ w.T
    # Minimum-norm solution of X @ delta.T = residual, without squaring
    # the condition number in the normal equations.
    q, r = np.linalg.qr(x.T, mode="reduced")
    if np.linalg.matrix_rank(r) != len(x):
        raise ValueError("remove duplicate contexts or reduce calibration set")
    return w + np.linalg.solve(r.T, residual).T @ q.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    reader = gguf.GGUFReader(args.student)
    tensors = {t.name: t.data for t in reader.tensors}
    w, b = tensors["bert.proj_w"], tensors["bert.proj_b"]
    if w.shape != (1024, 768) or w.dtype not in (np.float16, np.float32):
        raise ValueError("expected F16 or F32 RBT3 projection")
    x = np.fromfile(args.features / "student.f32", "<f4").reshape(-1, w.shape[1])
    y = np.fromfile(args.features / "teacher.f32", "<f4").reshape(-1, len(b))
    new = fit(x, y, w, b)
    estimated = (x @ new.T + b).astype(np.float32)
    if not np.array_equal(estimated, y):
        raise ValueError("projection misses target after F32 rounding, reduce calibration set")
    print("matched calibration tokens", len(x))
    writer = gguf.GGUFWriter(args.out, "gsv.bert")
    for name, field in reader.fields.items():
        if not name.startswith("GGUF.") and name != "general.architecture":
            writer.add_key_value(name, field.contents(), field.types[0])
    for t in reader.tensors:
        if t.tensor_type not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            raise ValueError("expected F32/F16 GGUF")
        writer.add_tensor(t.name, new if t.name == "bert.proj_w" else t.data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
