"""The organisers' rebuilt volume of PHerc1203 at the points of rebuild_sheet.py's folder OUT. Runs in the vc_tomography environment.

    $VC/python theirs.py OUT MESH      writes OUT/theirs.npy (linear between voxels) and OUT/theirs_cubic.npy"""
import sys

import numpy as np

from frames import Rebuilt
from sheet import points

out, mesh = sys.argv[1:3]
at, real = points(out, mesh)
volume = Rebuilt("PHerc1203/volumes/20261223201356-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
                 "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr", at[len(at) // 2], real)
for name, order in (("theirs", 1), ("theirs_cubic", 3)):
    np.save(f"{out}/{name}.npy", volume.read(at, order).astype("f2"))
