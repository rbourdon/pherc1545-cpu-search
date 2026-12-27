#!/usr/bin/env python3
"""Rebuild the layers of one traced sheet from a scroll's raw X-ray frames, on a CPU.

    python rebuild_sheet.py --scroll PHerc1545 --mesh SHEET.tifxyz --out OUT [--z 13000 13500]

SHEET.tifxyz (x.tif, y.tif, z.tif, meta.json) is in voxels of the scroll's published 9.4 um volume. OUT gets

    00.tif ... 20.tif          the rebuilt layers, 8 bit, in the grey scale of the published volume; 10.tif lies on the surface
    published/00.tif ...       the same points read from the published volume, for comparison
    mask.tif                   255 where the mesh really covers the pixel, 0 in bridged holes and outside
    settings.json              everything needed to make it again, and three quality figures
    halves.npz                 with --halves: the rebuild from the even and from the odd views, float16, in 1/cm

One pixel is one voxel (9.4 um). A layer is one voxel thick."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import tifffile
from scipy import ndimage as nd

import backproject
import grey
import remote
import surface

HERE = os.path.dirname(os.path.abspath(__file__))


def read_published(volume, at, mask):
    """The published volume at the points `at` (x, y, z), linear between voxels."""
    zyx = at[:, mask][..., ::-1]
    lo, hi = np.floor(zyx.min((0, 1))).astype(int) - 2, np.ceil(zyx.max((0, 1))).astype(int) + 3
    out = np.zeros((at.shape[0],) + mask.shape, np.uint8)
    block = remote.PublishedVolume(volume).box(lo, hi)
    out[:, mask] = np.clip(np.round(nd.map_coordinates(block, np.moveaxis(zyx - lo, -1, 0), order=1, output="f4")), 0, 255)
    return out


def write_layers(folder, layers):
    os.makedirs(folder, exist_ok=True)
    for i, layer in enumerate(layers):
        tifffile.imwrite(f"{folder}/{i:02d}.tif", layer, compression="zlib")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scroll", required=True, help="PHerc1545, PHerc0841, ... or a geometry file made by new_scroll/")
    p.add_argument("--mesh", required=True, help="tifxyz folder, in voxels of the published volume")
    p.add_argument("--out", required=True)
    for axis in "xyz":
        p.add_argument(f"--{axis}", nargs=2, type=float, default=(-np.inf, np.inf), metavar=("FROM", "TO"), help=f"only this range of {axis}")
    p.add_argument("--layers", type=int, default=21, help="odd number of layers (default 21)")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--max_points", type=float, default=30, help="stop if more million points than this are asked for (default 30)")
    p.add_argument("--no_bridge", action="store_true", help="leave holes of the mesh black")
    p.add_argument("--halves", action="store_true", help="also keep the rebuild from even and odd views")
    a = p.parse_args()
    if a.layers % 2 == 0:
        p.error("--layers must be odd")
    if os.path.exists(f"{a.out}/{a.layers:02d}.tif"):
        p.error(f"{a.out} holds a thicker stack from an earlier run; choose another folder")
    began = time.time()
    geometry = a.scroll if os.path.exists(a.scroll) else f"{HERE}/geometry/{a.scroll}.npz"
    if not os.path.exists(geometry):
        known = sorted(f[:-4] for f in os.listdir(f"{HERE}/geometry") if f.endswith(".npz"))
        p.error(f"no geometry for {a.scroll} yet (there is one for {', '.join(known)}); see new_scroll/README.md")

    # the points
    low, high = np.array([a.x[0], a.y[0], a.z[0]]), np.array([a.x[1], a.y[1], a.z[1]])
    grid, ok, step = surface.load(a.mesh)
    grid, ok, first = surface.crop(grid, ok, low, high)
    use = ok
    if a.no_bridge:
        near = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        grid = grid[tuple(near)]
    else:
        grid, use = surface.bridge(grid, ok)
    at, mask, real, corner = surface.points(grid, ok, use, step, a.layers, low, high)
    millions = a.layers * mask.sum() / 1e6
    print(f"{mask.shape[0]} x {mask.shape[1]} pixels, {a.layers} layers, {millions:.1f} million points", flush=True)
    if millions > a.max_points:
        p.error(f"that is over --max_points {a.max_points:g} million; take a smaller --z or --x range, or raise the limit "
                "(about 80 bytes of memory a point and thread)")

    scan = backproject.Scan(geometry)
    info = scan.info
    published = read_published(info["published_volume"], at, mask)

    # the rebuild: from published places to the rebuilt frame, then point by point
    flat = at[:, mask].reshape(-1, 3).astype("f8")
    moved = flat @ np.array(info["published_to_rebuilt"])[:, :3].T + np.array(info["published_to_rebuilt"])[:, 3]
    order = np.argsort(np.round(moved[:, 2] / 4), kind="stable")
    x, y, z = moved[order].T.astype("f4")
    values = scan.rebuild(x, y, z, threads=a.threads)
    halves = np.zeros((2, a.layers) + mask.shape, "f4")
    back = np.empty_like(values)
    back[:, order] = values
    halves[:, :, mask] = back.reshape(2, a.layers, -1)
    rebuilt = halves.sum(0)

    # grey scale and files
    quality = {"even_against_odd_views": float(np.corrcoef(halves[0][:, mask].ravel()[::5], halves[1][:, mask].ravel()[::5])[0, 1])}
    layers, fit = grey.like_published(rebuilt, published, mask)
    quality.update(fit)
    write_layers(f"{a.out}/published", published)
    write_layers(a.out, layers)
    tifffile.imwrite(f"{a.out}/mask.tif", real.astype(np.uint8) * 255, compression="zlib")
    if a.halves:
        np.savez_compressed(f"{a.out}/halves.npz", halves=halves.astype("f2"))
    code = b"".join(open(f"{HERE}/{f}", "rb").read() for f in ("backproject.c", "backproject.py", "surface.py", "grey.py"))
    settings = {
        "scroll": info["scroll"], "projections": info["projections"], "published_volume": info["published_volume"],
        "voxel_um": info["pixel_um"], "mesh": os.path.basename(os.path.normpath(a.mesh)), "range": {k: [str(v) for v in getattr(a, k)] for k in "xyz"},
        "layers": a.layers, "middle_layer": a.layers // 2, "layer_step_voxels": 1, "layers_rise_along": "cross(column step, row step)", "low_index": "out",
        "size": list(mask.shape), "row0": first[0] * step + corner[0], "col0": first[1] * step + corner[1], "pixels_per_node": step,
        "filters": {"paganin_delta_beta": 1000, "unsharp_strength": 4, "unsharp_sigma": 1.2}, "bridged_pixels": int((mask & ~real).sum()),
        "quality": quality, "code_sha256": hashlib.sha256(code).hexdigest(), "seconds": round(time.time() - began),
    }
    json.dump(settings, open(f"{a.out}/settings.json", "w"), indent=1)
    print(json.dumps(quality), f"\ndone in {time.time() - began:.0f} s: {a.out}", flush=True)


if __name__ == "__main__":
    main()
