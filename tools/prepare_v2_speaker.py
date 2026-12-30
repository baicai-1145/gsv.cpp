"""Prepare the ERes2NetV2 reference conditioning used by GPT-SoVITS v2Pro/Plus."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch


def resample(x, source, target):
    """Match gsv_resample's Hann-windowed sinc and floor-length convention."""
    if source == target:
        return x
    cutoff = .99 * min(1., target / source)
    width = 6 / cutoff
    size = len(x) * target // source
    out = np.zeros(size, np.float32)
    # Keep the convolution matrix local to a few thousand output samples.
    taps = np.arange(-int(width), int(width) + 2)
    for start in range(0, size, 4096):
        stop = min(start + 4096, size)
        time = np.arange(start, stop, dtype=np.float64) * source / target
        index = time.astype(np.int64)[:, None] + taps
        delta = time[:, None] - index
        coeff = cutoff * np.sinc(cutoff * delta) * (.5 + .5 * np.cos(np.pi * delta / width))
        coeff[(np.abs(delta) > width) | (index < 0) | (index >= len(x))] = 0.
        out[start:stop] = (coeff * x[index.clip(0, len(x)-1)]).sum(axis=1)
    return out


def embedding(model, fbank, wav):
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"{wav} has empty or invalid audio")
    audio = resample(audio.mean(axis=1), sr, 32000)
    if len(audio) < 800:
        raise ValueError(f"{wav} is shorter than one 25 ms feature frame")
    peak = float(np.max(np.abs(audio)))
    if peak == 0:
        raise ValueError(f"{wav} is silent")
    audio /= max(1.0, min(2.0, peak))
    data = torch.from_numpy(resample(audio, 32000, 16000))
    features = fbank(data.unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0)
    vector = model.forward3(features.unsqueeze(0))
    if vector.shape != (1, 20480) or not torch.isfinite(vector).all():
        raise ValueError(f"invalid ERes2NetV2 result for {wav}")
    return vector.numpy().astype("<f4").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eres2net-dir", type=Path, required=True, help="GPT_SoVITS/eres2net source directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="pretrained_eres2netv2w24s4ep4.ckpt")
    parser.add_argument("wav", type=Path, nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(args.eres2net_dir.resolve()))
    from ERes2NetV2 import ERes2NetV2
    from kaldi import fbank

    torch.set_num_threads(1)
    model = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        for wav in args.wav:
            data = embedding(model, fbank, wav)
            dest = Path(str(wav) + ".sv.f32")
            work = dest.parent / ".tmp"
            work.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=work) as folder:
                staged = Path(folder) / "speaker.f32"
                staged.write_bytes(data)
                os.replace(staged, dest)
            print(f"{dest} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
