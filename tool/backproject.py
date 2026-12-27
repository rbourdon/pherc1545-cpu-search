"""Rebuild chosen points of a scroll from its raw X-ray frames, on a CPU, without making slices or a volume.

For an ESRF BM18 helical pair (two spiral scans, HA and TA, with the scroll moved sideways between them) this reads only the
detector rows that the points need, by byte ranges from the public bucket. Each view goes through the steps of the published
volumes: flat field, Paganin filter and unsharp mask, logarithm, weights where the two scans overlap, ramp filter. Then every
view is added to every point at the view's own measured angle, height and lens distortion (backproject.c).

    scan = Scan("geometry/PHerc1545.npz")
    halves = scan.rebuild(x, y, z)     # 2 x N, in 1/cm: the sum is the picture, the difference shows its noise

x, y, z are voxels of the rebuilt frame: x and y counted from the rotation axis, z the slice. Points sorted by z run fastest."""
import ctypes
import hashlib
import io
import json
import os
import queue
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

import remote

ROWS, COLS, PER_FILE = 1104, 2208, 100  # one frame, and frames in a detector file
WAVELENGTH_KEV = 12.398419843e-10  # metres times keV
POSE = ("row", "row_per_col", "axis", "col_per_row", "row_scale", "angle_deg", "angle_deg_per_row")
DISTORTION_TERMS = {(0, 0): 0, (1, 0): 1, (2, 0): 2, (3, 0): 3, (1, 1): 4, (2, 1): 5, (1, 2): 6, (0, 1): 7, (0, 2): 8, (0, 3): 9}
PUBLISHED_FILTERS = (1000.0, 4.0, 1.2)  # Paganin delta/beta, unsharp strength, unsharp sigma in pixels

pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def library():
    """backproject.c compiled for this machine, once for each version of the source."""
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backproject.c")
    folder = os.path.join(os.environ.get("XDG_CACHE_HOME", tempfile.gettempdir()), "scroll-sheet-rebuild")
    os.makedirs(folder, exist_ok=True)
    out = f"{folder}/{hashlib.sha256(open(source, 'rb').read()).hexdigest()[:16]}.so"
    if not os.path.exists(out):
        flags = ["-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC"]
        subprocess.run(["gcc", *flags, source, "-o", out + ".tmp", "-lfftw3f", "-lm"], check=True)
        os.replace(out + ".tmp", out)
    lib = ctypes.CDLL(out)
    lib.ctx_new.restype = ctypes.c_void_p
    return lib


def fade(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


class Scan:
    def __init__(self, geometry):
        g = np.load(geometry)
        self.info = json.loads(str(g["info"]))
        self.pixel_um, self.frames, self.turn = (self.info[k] for k in ("pixel_um", "frames", "frames_per_turn"))
        self.pool, self.files, self.lib = remote.connections(), {}, library()
        across, along = np.zeros(10), np.zeros(10)
        for i, j, u, v in zip(g["map_i"], g["map_j"], g["map_eu"], g["map_ev"]):
            across[DISTORTION_TERMS[int(i), int(j)]], along[DISTORTION_TERMS[int(i), int(j)]] = u, v
        self.distortion = np.r_[g["map_c0"], g["map_cs"], g["map_v0"], g["map_vs"], across, along].astype(np.float64)
        self.scans = {}
        for name in ("HA", "TA"):
            view = np.arange(self.frames)
            s = {k: np.polyval(g[f"{name}_{k}_line"], view) + g[f"{name}_{k}"] for k in POSE}  # a line plus what it leaves
            s["dark"] = np.ascontiguousarray(g[f"{name}_dark"] / np.float32(256))
            s["flat_first"], s["flat_last"] = (np.ascontiguousarray(f * np.float32(2)) for f in g[f"{name}_flats"])
            self.scans[name] = s
        # weights of the detector columns: opposite rays of one scan, and the two scans, share each line through the scroll once
        axis_a, axis_t, col = self.scans["HA"]["axis"].mean(), self.scans["TA"]["axis"].mean(), np.arange(COLS)
        overlap, start, end = min(COLS - 1 - axis_a, 218.0) - 4, -axis_a + 8, COLS - 1 - axis_t - 8
        a, t = col - axis_a, col - axis_t
        self.scans["HA"]["weight"] = (fade((a - start) / (end - start)) * fade((overlap - a) / (2 * overlap))).astype("f4")
        self.scans["TA"]["weight"] = (1 - fade((t - start) / (end - start))).astype("f4")

    # ---- raw frames

    def url(self, name, frame):
        return self.info["frames_url"].format(scan=name, file=frame // PER_FILE)

    def frame_starts(self, name):
        """The byte at which each of a file's 100 frames starts, from the file's own index (the same in every file)."""
        if name not in self.files:
            url, pool = self.url(name, 0), self.pool

            class Remote(io.RawIOBase):
                size, at = int(pool.request("HEAD", url).headers["Content-Length"]), 0

                def readable(self):
                    return True

                def seekable(self):
                    return True

                def seek(self, offset, whence=0):
                    self.at = offset + (0, self.at, self.size)[whence]
                    return self.at

                def tell(self):
                    return self.at

                def readinto(self, buffer):
                    n = min(len(buffer), self.size - self.at)
                    buffer[:n] = remote.get_range(pool, url, self.at, n) if n else b""
                    self.at += n
                    return n

            found = []
            with h5py.File(io.BufferedReader(Remote(), 1 << 16), "r") as f:
                f.visititems(lambda _, o: found.append(o) if isinstance(o, h5py.Dataset) and o.ndim == 3 else None)
                d = found[0]
                if d.shape != (PER_FILE, ROWS, COLS) or d.dtype != np.uint16 or d.chunks != (1, ROWS, COLS) or d.compression:
                    raise ValueError(f"frames stored in an unexpected way: {d.shape} {d.dtype} {d.chunks} {d.compression}")
                self.files[name] = [d.id.get_chunk_info(i).byte_offset for i in range(PER_FILE)]
        return self.files[name]

    def rows(self, name, frame, first, count):
        start = self.frame_starts(name)[frame % PER_FILE] + first * COLS * 2
        return np.frombuffer(remote.get_range(self.pool, self.url(name, frame), start, count * COLS * 2), np.uint16)

    # ---- which views, which rows

    def views(self, name, x, y, z0, z1, tail_every):
        """The views that see the points, the first and last detector row needed of each, and which of them give tails."""
        s, margin = self.scans[name], 30
        view = np.nonzero((z1 + s["row"] > 0) & (z0 + s["row"] < ROWS))[0]
        first = np.clip(np.floor(z0 + s["row"][view]) - 3 - margin, 0, ROWS).astype(int)
        last = np.clip(np.ceil(z1 + s["row"][view]) + 4 + margin, 0, ROWS).astype(int)
        tall = last - first > 12
        seen = np.nonzero(s["weight"] > 0.03)[0]
        u0, u1 = seen[0] - s["axis"].mean() - 3, seen[-1] - s["axis"].mean() + 3
        sample = np.arange(0, len(x), max(1, len(x) // 3000))
        angle, hit = np.radians(s["angle_deg"][view]), np.zeros(len(view), bool)
        for q in range(0, len(view), 4096):  # a sheet on one side of the axis falls beside the detector in half of one scan
            u = np.outer(np.cos(angle[q : q + 4096]), x[sample]) + np.outer(np.sin(angle[q : q + 4096]), y[sample])
            hit[q : q + 4096] = ((u > u0) & (u < u1)).any(1)
        tail = tall & (np.arange(len(view)) % tail_every == 0) if tail_every else np.zeros(len(view), bool)
        keep = (tall & hit) | tail
        return view[keep], first[keep], last[keep], tail[keep]

    # ---- the rebuild

    def rebuild(self, x, y, z, filters=PUBLISHED_FILTERS, threads=None, connections=24, batch=48, tail_every=8, log=print):
        """The value at each point from the even and from the odd views, 2 x N, in 1/cm.

        tail_every: a filtered detector row doesn't end where the detector ends. What lies beyond the edge is smooth, so it is
        added from every 8th view only. Without it (0) the picture has false steps on circles round the axis."""
        began, threads, F = time.time(), threads or os.cpu_count(), ctypes.c_float
        x, y = np.ascontiguousarray(x, "f4"), np.ascontiguousarray(-np.asarray(y), "f4")  # the frames' y points the other way
        z, n = np.ascontiguousarray(z, "f4"), len(x)
        z0, z1, radius = float(z.min()), float(z.max()), float(np.hypot(x, y).max())
        strength = np.pi * WAVELENGTH_KEV / self.info["energy_kev"] * self.info["distance_m"] / (self.pixel_um * 1e-6) ** 2
        need = min(ROWS, int(z1 - z0) + 9 + 60)
        height = min(s for e in range(1, 12) for s in (2**e * k for k in (3, 5, 9, 15, 25, 45)) if s >= need)
        recipe = np.array([filters[0] * strength, filters[1], filters[2]], np.float64)
        ctx = ctypes.c_void_p(self.lib.ctx_new(ROWS, COLS, height, 2304, 4608, 1, pointer(recipe), 2))
        jobs = [(k, *self.views(k, x, y, z0, z1, tail_every)) for k in ("HA", "TA")]
        total = sum(len(j[1]) for j in jobs)
        gb = sum((j[3] - j[2]).sum() for j in jobs) * COLS * 2 / 1e9
        log(f"{n} points, slices {z0:.0f} to {z1:.0f}, {total} views, {gb:.1f} GB to read", flush=True)
        out, beyond = np.zeros((threads, 2, n), "f4"), np.zeros((threads, n), "f4")
        self.lib.omp_set_num_threads(threads)
        done, waited, low, high = 0, 0.0, 2.0, ROWS - 3.0
        with ThreadPoolExecutor(connections) as net:
            for name, view, first, last, tail in jobs:
                s = self.scans[name]
                pose = np.stack([s[k][view] for k in POSE], 1).astype(np.float64)
                pitch = abs(s["row"][self.turn :] - s["row"][: -self.turn]).mean()  # how far a turn moves, in rows
                blend, scale = (high - low) - pitch, 2 * np.pi / self.turn / (self.pixel_um * 1e-4)
                self.frame_starts(name)
                ask = lambda q: [net.submit(self.rows, name, *map(int, a)) for a in zip(view[q], first[q], last[q] - first[q])]
                parts, waiting = [slice(i, i + batch) for i in range(0, len(view), batch)], queue.Queue()
                for q in parts[:5]:
                    waiting.put(ask(q))
                for i, q in enumerate(parts):
                    t = time.time()
                    data = [w.result() for w in waiting.get()]
                    waited += time.time() - t
                    if i + 5 < len(parts):
                        waiting.put(ask(parts[i + 5]))
                    raw, count, top = np.concatenate(data), (last[q] - first[q]).astype(np.int32), first[q].astype(np.int32)
                    start = (np.r_[0, np.cumsum(count)[:-1]] * COLS).astype(np.int64)
                    half, age, p = (view[q] % 2).astype(np.int32), (view[q] / self.frames).astype("f4"), np.ascontiguousarray(pose[q])
                    images = [pointer(s[k]) for k in ("dark", "flat_first", "flat_last", "weight")]
                    where = [pointer(self.distortion), ctypes.c_long(n), pointer(x), pointer(y), pointer(z)]
                    even = np.ones(len(data), "f4")
                    self.lib.run(ctx, len(data), *map(pointer, (raw, start, top, count, p, half, age, even)), *images, *where,
                                 F(low), F(high), F(blend), F(scale), pointer(out))
                    g = np.nonzero(tail[q])[0]
                    if len(g):
                        some = [np.ascontiguousarray(a[g]) for a in (start, top, count, p, age)]
                        self.lib.tails(ctx, len(g), pointer(raw), *map(pointer, some), *images, *where, F(radius),
                                       F(low), F(high), F(blend), F(scale * tail_every), pointer(beyond))
                    done += len(data)
                    if i % 60 == 0:
                        log(f"  {done} of {total} views, {time.time() - began:.0f} s, {waited:.0f} s of it for the network", flush=True)
        return out.sum(0) + beyond.sum(0) / 2
