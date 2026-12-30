"""Read the tensor dictionaries in GPT-SoVITS fine-tunes without importing training code."""
import io
import pickle
import shutil

import torch


class _Config:
    """Inert stand-in for the utils.HParams metadata in some training checkpoints."""

    def __getitem__(self, key):
        return vars(self)[key]


def load_checkpoint(path):
    with open(path, "rb") as f:
        header = f.read(4)
        f.seek(0)
        source = f
        if header[:2].isdigit() and header[2:] == b"\x03\x04":
            # Some S2 releases replace the first two ZIP bytes with a model tag.
            source = io.BytesIO()
            source.write(b"PK")
            f.seek(2)
            shutil.copyfileobj(f, source)
            source.seek(0)
        try:
            return torch.load(source, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as exc:
            if "utils.HParams" not in str(exc):
                raise
            source.seek(0)
            with torch.serialization.safe_globals([(_Config, "utils.HParams"),
                                                   (_Config, "GPT_SoVITS.utils.HParams")]):
                return torch.load(source, map_location="cpu", weights_only=True)
