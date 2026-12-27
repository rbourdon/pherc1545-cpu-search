"""Read a stack of layers with a public ink reader, on a CPU (see get_readers.sh).

    $READERS/env/bin/python read_ink.py LAYERS OUT.npy --reader argus-v3 [--mask MASK.tif] [--forward]

LAYERS is a folder of 00.tif ... or a .npy file of 8-bit layers with the sheet in the middle. The written side of the meshes used
here is the one seen from the highest layer, so the layers are read from the last to the first unless --forward is given.
OUT.npy holds the reader's ink value from 0 to 1 for every pixel."""
import argparse
import os
import sys
import types

import numpy as np
import tifffile
import torch

READERS = os.environ["READERS"]


def organisers_model(path):
    """reader-v4 and argus-v3 use the organisers' network; only its model code is loaded, and the weights without pickled code."""
    for name, where in (("vesuvius", [f"{READERS}/villa/vesuvius/src/vesuvius"]), ("vc_reader", []), ("vc_reader.transforms", []), ("vc_reader.images", []), ("vc_reader.reader", [])):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = where
    sys.modules["vc_reader.reader"].ZarrWriter = object
    sys.path.insert(0, f"{READERS}/villa/vesuvius/src")
    from vesuvius.ink_detection.models.checkpoint import config_from_checkpoint, select_inference_weights
    from vesuvius.ink_detection.models.model import make_model

    saved = torch.load(path, map_location="cpu", weights_only=True)
    loss = saved["config"].get("loss")
    if isinstance(loss, dict) and isinstance(loss.get("terms"), list):  # only used in training; one of the names isn't in this version
        known = [t for t in loss["terms"] if t.get("name") == "LabelSmoothedDCAndBCELoss"]
        loss["terms"] = known or [{"name": "LabelSmoothedDCAndBCELoss", "weight": 1.0}]
    model = make_model(config_from_checkpoint(saved))
    weights = {k.removeprefix("module."): v for k, v in select_inference_weights(saved)[1].items()}
    model.load_state_dict(weights, strict=True)
    depth, side = (int(v) for v in saved["config"].get("patch_size", [17, 128, 128])[:2])
    return model.eval(), depth, side


def normal(crop):
    """A crop with its median at 0 and its spread at 1, after cutting the lowest and highest hundredth."""
    c = np.clip(crop.astype("f8"), *np.percentile(crop, [1, 99]))
    middle = np.median(c)
    spread = 1.4826 * np.median(abs(c - middle))
    return ((c - middle) / (spread if spread > 1e-6 else max(crop.std(), 1e-6))).astype("f4")


def read(layers, model, side):
    """Crops that overlap by half, added up with a window that fades to their edges."""
    h, w = layers.shape[1:]
    starts = lambda n: sorted({*range(0, max(n - side, 0) + 1, side // 2), max(n - side, 0)})
    window = np.outer(np.hanning(side + 2)[1:-1], np.hanning(side + 2)[1:-1]).astype("f4")
    total, weight = np.zeros((h, w), "f4"), np.full((h, w), 1e-6, "f4")
    for y in starts(h):
        for x in starts(w):
            crop = layers[:, y : y + side, x : x + side]
            dy, dx = crop.shape[1:]
            if (crop > 0).mean() * dy * dx / side**2 < 0.3:
                continue
            crop = np.pad(crop, ((0, 0), (0, side - dy), (0, side - dx)))
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                ink = model(torch.from_numpy(normal(crop))[None, None])
            ink = ink.get("ink", next(iter(ink.values()))) if isinstance(ink, dict) else ink
            ink = torch.sigmoid((ink[0] if isinstance(ink, (list, tuple)) else ink).float())[0, 0].numpy()
            total[y : y + dy, x : x + dx] += (ink * window)[:dy, :dx]
            weight[y : y + dy, x : x + dx] += window[:dy, :dx]
    return total / weight


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("layers")
    p.add_argument("out")
    p.add_argument("--reader", required=True, choices=["reader-v4", "reader-v5", "argus-v3"])
    p.add_argument("--mask")
    p.add_argument("--forward", action="store_true")
    a = p.parse_args()
    v = np.load(a.layers) if a.layers.endswith(".npy") else np.stack([tifffile.imread(f"{a.layers}/{f}") for f in sorted(os.listdir(a.layers)) if f[:-4].isdigit()])
    empty = v[len(v) // 2] == 0
    if a.reader == "reader-v5":
        sys.path.insert(0, f"{READERS}/reader-v5/src")
        from reader_v5 import infer
        from reader_v5.network import load_reader

        depth, model = 21, load_reader(f"{READERS}/weights/reader-v5.pt", "cpu")
    else:
        model, depth, side = organisers_model(f"{READERS}/weights/{a.reader}.pth")
    first = len(v) // 2 - depth // 2
    v = v[first : first + depth]
    v = np.ascontiguousarray(v if a.forward else v[::-1])
    if a.reader == "reader-v5":
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ink = infer._read_once(model, infer.centre_layers(v), 0.5, 1, "cpu")[0]
    else:
        ink = read(v, model, side)
    ink = np.clip(ink, 0, 1).astype("f4")
    ink[empty | (tifffile.imread(a.mask) == 0 if a.mask else False)] = 0
    np.save(a.out, ink.astype("f2"))


if __name__ == "__main__":
    main()
