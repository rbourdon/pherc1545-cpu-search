"""Put a piece's ink maps, the known ink and one layer of each version into maps/PIECE.npz, which the other scripts here read.

    python collect.py WORK      reads WORK/PIECE/{published,rebuilt,sharper}_{argus-v3,reader-v4,reader-v5}.npy and the layers

The known ink is moved by one shift for each piece, the one that fits the mean map of the published and rebuilt layers best."""
import json
import os
import sys

import cv2
import numpy as np
import tifffile

HERE, READERS = os.path.dirname(os.path.abspath(__file__)), ("reader-v4", "argus-v3", "reader-v5")
work = sys.argv[1]
os.makedirs(f"{HERE}/maps", exist_ok=True)
for piece in "krl":
    d = f"{work}/{piece}"
    maps = {f"{v}_{r}": np.load(f"{d}/{v}_{r}.npy").astype("f4") for v in ("published", "rebuilt", "sharper") for r in READERS}
    h, w = maps["published_argus-v3"].shape
    s = json.load(open(f"{d}/out/settings.json"))
    r0, c0 = s["row0"], s["col0"]
    known, part = np.zeros((h, w), "f4"), np.load(f"{d}/known_ink.npy")[r0 : r0 + h, c0 : c0 + w] / 255.0
    known[: part.shape[0], : part.shape[1]] = part
    inside = np.zeros((h, w), bool)
    inside[16:-16, 16:-16] = True
    mean = np.mean([maps[f"{v}_{r}"] for v in ("published", "rebuilt") for r in READERS], 0)[inside][::23]
    soft = cv2.GaussianBlur(known, (0, 0), 4)
    fit = lambda dy, dx: np.corrcoef(mean, np.roll(soft, (dy, dx), (0, 1))[inside][::23])[0, 1]
    shift = max((fit(dy, dx), dy, dx) for dy in range(-14, 9, 2) for dx in range(-14, 9, 2))[1:]
    middle = {f"layer_{v}": tifffile.imread(f"{d}/out/{f}10.tif") for v, f in (("published", "published/"), ("rebuilt", ""), ("sharper", "sharper/"))}
    np.savez_compressed(f"{HERE}/maps/{piece}.npz", known=np.round(np.roll(known, shift, (0, 1)) * 255).astype("u1"), shift=shift, **middle,
                        **{k: np.round(np.clip(m, 0, 1)[:h, :w] * 255).astype("u1") for k, m in maps.items()})
    print(piece, (h, w), "known ink moved by", shift)
