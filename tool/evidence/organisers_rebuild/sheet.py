"""The points of the compared sheet, exactly as rebuild_sheet.py laid them out for the folder OUT."""
import json
import os
import sys

import numpy as np

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [TOOL, os.path.join(TOOL, "new_scroll")]
import surface


def points(out, mesh):
    """Places [layer, row, column, (x, y, z)] in voxels of the published volume, and the mask of real pixels."""
    s = json.load(open(f"{out}/settings.json"))
    low, high = (np.array([float(s["range"][k][i]) for k in "xyz"]) for i in (0, 1))
    grid, ok, step = surface.load(mesh)
    grid, ok, _ = surface.crop(grid, ok, low, high)
    grid, use = surface.bridge(grid, ok)
    at, _, real, _ = surface.points(grid, ok, use, step, s["layers"], low, high)
    return at, real
