"""Reading a volume that the organisers rebuilt with vc_tomography, on points given in voxels of the older published volume.

Needs their vc_reader (part of the vc_tomography environment), because these volumes are stored with their vc-delta3d codec."""
import numpy as np
from scipy import ndimage as nd

import sheet  # puts the tool's folder on the path
import remote
from locate import find


class Rebuilt:
    def __init__(self, theirs, published, middle, real):
        """middle: places [row, column, (x, y, z)] on the sheet; the two frames are laid on each other on blocks round 20 of them."""
        from vc_reader.reader import ZarrReader

        self.volume, old = ZarrReader.open(f"{remote.BUCKET}{theirs}/0"), remote.PublishedVolume(published)
        size, reach, rows, (h, w) = np.array([32, 72, 72]), np.array([48, 16, 16]), [], real.shape
        for i in np.linspace(40, h - 41, 5).astype(int):
            for j in np.linspace(40, w - 41, 4).astype(int):
                if real[i, j]:
                    c = middle[i, j, ::-1].round().astype(int)
                    lo = c - size // 2
                    shift, best, other = find(old.box(lo, lo + size).astype("f4"), self.box(lo - reach, lo + size + reach))
                    print("x, y, z", c[::-1], "rebuilt minus published (z, y, x)", shift.round(2), f"match {best:.2f}, elsewhere {other:.2f}", flush=True)
                    if best > other + 0.1:
                        rows.append([*c[::-1], *shift[::-1]])
        rows = np.array(rows, float)
        self.centre = rows[:, :3].mean(0)
        g, keep = np.c_[rows[:, :3] - self.centre, np.ones(len(rows))], np.ones(len(rows), bool)
        for _ in range(3):
            self.fit = np.linalg.lstsq(g[keep], rows[keep, 3:], rcond=None)[0]
            left = np.abs(g @ self.fit - rows[:, 3:]).max(1)
            keep = left < max(0.5, 3 * np.median(left))
        print(f"{keep.sum()} of {len(rows)} places kept; the fit leaves", np.abs(g @ self.fit - rows[:, 3:])[keep].mean(0).round(2), "voxels (x, y, z)")

    def box(self, lo, hi):
        return np.asarray(self.volume[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]).astype("f4")

    def read(self, at, order=1, part=256):
        """The volume at points [layer, row, column, (x, y, z)]: linear between voxels, as published layers are read, or cubic (3)."""
        out = np.zeros(at.shape[:3], "f4")
        for i in range(0, at.shape[1], part):
            for j in range(0, at.shape[2], part):
                q = at[:, i : i + part, j : j + part].astype("f8")
                q = (q + (q - self.centre) @ self.fit[:3] + self.fit[3])[..., ::-1]
                lo, hi = np.floor(q.min((0, 1, 2))).astype(int) - 8, np.ceil(q.max((0, 1, 2))).astype(int) + 9
                out[:, i : i + part, j : j + part] = nd.map_coordinates(self.box(lo, hi), np.moveaxis(q - lo, -1, 0), order=order, output="f4")
        return out
