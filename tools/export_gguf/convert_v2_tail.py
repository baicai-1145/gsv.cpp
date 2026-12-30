"""Export one shared v2 decoder tail, including its fixed training probes."""

import argparse
from pathlib import Path

import gguf
import torch


def _tensor(value, name, shape):
    if (not isinstance(value, torch.Tensor) or not value.is_floating_point()
            or tuple(value.shape) != shape):
        raise ValueError(f"{name} must be a floating point tensor of shape {shape}")
    return value.detach().to(device="cpu", dtype=torch.float32)


@torch.inference_mode()
def export(state, dst):
    cfg, ema = state["cfg"], state["ema"]
    dim, rank, cut = cfg["dim"], cfg["rank"], cfg["cut"]
    base, dils = cfg.get("base", 96), tuple(cfg["dils"])
    if (base not in (64, 96) or dim not in (48, 64) or rank not in (96, 128)
            or cut not in (3, 32, 33) or cfg["act"] != "lrelu"
            or dils not in ((1, 3, 5), (1, 3, 5, 3), (1, 2, 4, 2))):
        raise ValueError("unsupported v2 decoder tail configuration")
    phases = 2 if cut % 10 == 3 else 1
    inputs = 2 * base if cut >= 30 else base

    def weight(name, *shape):
        return _tensor(ema[name], name, shape)

    probe = _tensor(state["probe"], "probe", (4, base // phases, 3072 * phases))
    params = torch.tensor([cfg["ridge"], weight("temp").exp(), weight("dc")],
                          dtype=torch.float32)
    scale = weight("scale", 1, inputs, 1, 1).flatten()
    if not ((params > 0).all() and (scale > 0).all()):
        raise ValueError("invalid projection parameters or input scale")
    tensors = {
        "probe": probe.transpose(0, 1).flatten(1),
        "center": weight("cent", 1, inputs, 1, 1).flatten(),
        "scale": scale,
        "params": params,
    }
    names = ["start"] + [f"blocks.{i}.conv{j}" for i in range(len(dils)) for j in (1, 2)]
    for i, name in enumerate(names):
        n = inputs if i == 0 else dim
        tensors[f"layer{i}.weight"] = weight(name + ".weight", dim, n, 1, 3).squeeze(2)
        tensors[f"layer{i}.bias"] = weight(name + ".bias", dim)

    # Fold the fixed output basis into the last convolution.
    basis = weight("basis", 4, 4).T
    last = weight("end.weight", 4, dim, 1, 3)
    tensors["out.weight"] = (basis @ last.flatten(1)).reshape(4, dim, 3)
    tensors["out.bias"] = basis @ weight("end.bias", 4)
    tensors["projection"] = weight("key.weight", rank, 3 * dim, 1, 1).flatten(1)

    for name, value in tensors.items():
        if not value.isfinite().all():
            raise ValueError(f"non-finite tail tensor {name}")
    writer = gguf.GGUFWriter(dst, "gsv-v2-tail")
    try:
        writer.add_uint32("gsv-v2-tail.version", 1)
        writer.add_uint32("gsv-v2-tail.cut", cut)
        writer.add_uint32("gsv-v2-tail.channels", 8 * base)
        writer.add_string("gsv-v2-tail.dilation", ",".join(map(str, dils)))
        for name, value in tensors.items():
            writer.add_tensor("tail." + name, value.contiguous().numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="training bundle with cfg, ema and probe")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(torch.load(args.checkpoint, map_location="cpu", weights_only=True), args.output)
