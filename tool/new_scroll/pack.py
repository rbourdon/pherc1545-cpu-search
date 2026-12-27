"""Put a scroll's measured geometry, darks, flats and its place in the published volume into one file for rebuild_sheet.py."""
import json

import numpy as np

POSE = ("row", "row_per_col", "axis", "col_per_row", "row_scale", "angle_deg", "angle_deg_per_row")


def published_to_rebuilt(matches, centre):
    """3 x 4 matrix: (x, y, z) of the published volume to (x, y) from the rotation axis and slice z of the rebuilt frame.

    matches: rows x, y, z (published), slice (rebuilt), then published minus rebuilt along z, y, x, and the match (0 to 1)."""
    m = matches[matches[:, 7] > 0.45]
    if not len(m):
        return np.eye(3, 4), m
    if len(m) >= 8:
        g = np.c_[m[:, :3], np.ones(len(m))]
        dz, dy, dx = (np.linalg.lstsq(g, m[:, k], rcond=None)[0] for k in (4, 5, 6))
    else:  # too few places for a tilt: the drift along z and one shift
        slope = np.polyfit(m[:, 2], m[:, 4], 1) if np.ptp(m[:, 2]) > 1000 else np.array([0, np.median(m[:, 4])])
        dz, dy, dx = np.r_[0, 0, slope], np.r_[0, 0, 0, np.median(m[:, 5])], np.r_[0, 0, 0, np.median(m[:, 6])]
    out = np.eye(3, 4) - np.stack([dx, dy, dz])
    out[:2, 3] -= centre
    return out, m


def pack(out, scroll, projections, name, pixel_um, frames, frames_per_turn, volume, poses, arrays, matches, centre, notes="", distance_m=1.2):
    data = {}
    for scan, a in (("HA", "main"), ("TA", "companion")):
        for k in POSE:
            v = np.asarray(poses[f"{scan}_{k}"], float)
            v = np.degrees(np.unwrap(np.radians(v))) if k == "angle_deg" else v
            line = np.polyfit(np.arange(len(v)), v, 1)
            data[f"{scan}_{k}_line"], data[f"{scan}_{k}"] = line, (v - np.polyval(line, np.arange(len(v)))).astype("f4")
        data[f"{scan}_dark"] = np.round(arrays[a + "_dark"] * 256).astype(np.uint16)  # counts x 256
        data[f"{scan}_flats"] = np.round(arrays[a + "_flats"] / 2).astype(np.uint16)  # counts / 2, before and after the scan
    for k in ("i", "j", "eu", "ev", "c0", "cs", "v0", "vs"):
        data[f"map_{k}"] = poses[f"map_{k}"]
    matrix, used = published_to_rebuilt(matches, centre)
    info = {
        "scroll": scroll, "projections": projections, "published_volume": volume, "pixel_um": pixel_um, "energy_kev": 113.0, "distance_m": distance_m,
        "frames": int(frames), "frames_per_turn": int(frames_per_turn),
        "frames_url": f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{projections}/{{scan}}/{name}_{{scan}}_0001/scan0005/det3_{{file:04d}}.h5",
        "published_to_rebuilt": matrix.tolist(), "matched_places": [[round(float(v), 3) for v in row] for row in used],
        "matched_places_columns": "x, y, z published; slice rebuilt; published minus rebuilt z, y, x; match", "notes": notes,
    }
    np.savez_compressed(out, info=json.dumps(info), **data)
    return info
