"""A written sheet of PHerc0139 on the published volume and on the volume the organisers rebuilt from the same frames, and its known ink.

    $VC/python layers.py w047 WORK       in the vc_tomography environment; writes WORK/{published,rebuilt}/00.tif ... and WORK/known_ink.npy

w047 is on neither training list stored in argus-v3 and reader-v4. w040 is on both, so it is no fair test; it was read first.

The rebuilt volume is the organisers' own (made with vc_tomography, December 2026), not ours: this is a second scroll for the question
whether corrected geometry helps the ink readers. The known ink is their ink map of the scroll's 2.4 um scan on the same sheet."""
import os
import sys
import urllib.request

import cv2
import numpy as np
import tifffile
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "organisers_rebuild"))
from frames import Rebuilt
import grey
import remote
import surface
from rebuild_sheet import read_published, write_layers

SHEETS = {"w047": ("20260206000001", "w047_2026020613", (27, 104, 32, 129)), "w040": ("20250831000000", "w040_2025083102", (20, 97, 80, 177))}
key, name, (R0, R1, C0, C1) = SHEETS[sys.argv[1]]  # rows and columns of the mesh: 1.5 x 1.8 cm
SHEET = f"PHerc0139/segments/{key}-{name}"
MESH = f"{SHEET}/mesh/{key}-on-20250728140407-9.362um.tifxyz"
INK = f"{SHEET}/ink-detection/PHerc0139-{key}-2.399um-0.22m-78keV-volume-20260102150214-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif"
PUBLISHED = "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr"
REBUILT = "PHerc0139/volumes/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr"

work = sys.argv[2]
os.makedirs(f"{work}/mesh", exist_ok=True)
for f in ("x.tif", "y.tif", "z.tif", "meta.json"):
    if not os.path.exists(f"{work}/mesh/{f}"):
        urllib.request.urlretrieve(f"{remote.BUCKET}{MESH}/{f}", f"{work}/mesh/{f}")
if not os.path.exists(f"{work}/ink.tif"):
    urllib.request.urlretrieve(remote.BUCKET + INK, f"{work}/ink.tif")
grid, ok, step = surface.load(f"{work}/mesh")
ink = tifffile.imread(f"{work}/ink.tif")
q = ink.shape[0] / grid.shape[0]
ink = cv2.resize(ink[int(R0 * q) : int(R1 * q), int(C0 * q) : int(C1 * q)], ((C1 - C0) * step, (R1 - R0) * step), interpolation=cv2.INTER_AREA)
grid, use = surface.bridge(grid[R0:R1, C0:C1].copy(), ok[R0:R1, C0:C1])
nowhere = np.full(3, np.inf)
at, mask, real, corner = surface.points(grid, ok[R0:R1, C0:C1], use, step, 21, -nowhere, nowhere)
np.save(f"{work}/known_ink.npy", ink[corner[0] : corner[0] + mask.shape[0], corner[1] : corner[1] + mask.shape[1]])
published = read_published(PUBLISHED, at, mask)
write_layers(f"{work}/published", published)
rebuilt = Rebuilt(REBUILT, PUBLISHED, at[10], real).read(at)
write_layers(f"{work}/rebuilt", grey.like_published(rebuilt, published, mask)[0])
tifffile.imwrite(f"{work}/mask.tif", real.astype("u1") * 255, compression="zlib")
print("size", mask.shape)
