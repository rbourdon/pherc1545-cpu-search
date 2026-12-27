"""Sparse in-memory view of a remote binary map (uint8 zarr, nonzero = sheet), in 64^3 blocks that numba code can read."""

import concurrent.futures as cf, os, threading
import numpy as np, zarr

BS = 64


class BlockVol:
    """index[bz, by, bx] is -1 (not loaded) or a slot in pool. Slot 0 is all zeros (empty or outside)."""

    def __init__(self, url, level=0, max_blocks=60000, workers=24, cache=None, gray=False):
        self.gray = gray
        self.a = zarr.open_array(
            store=zarr.storage.FsspecStore.from_url(f"{url.rstrip('/')}/{level}", read_only=True), mode="r"
        )
        self.shape = self.a.shape
        self.cs = self.a.chunks[0]
        self.cache = cache
        assert self.cs % BS == 0
        self.index = np.full([(s + BS - 1) // BS for s in self.shape], -1, np.int32)
        self.pool = np.zeros(
            (max_blocks, BS, BS, BS if gray else BS // 8), np.uint8
        )  # one bit per voxel, 32 KB per block
        self.n = 1
        self.lock = threading.Lock()
        self.ex = cf.ThreadPoolExecutor(workers)
        self.bytes = 0
        if cache:
            os.makedirs(cache, exist_ok=True)

    def _chunk(self, c):
        f = f"{self.cache}/{c[0]}_{c[1]}_{c[2]}.npz" if self.cache else None
        if f and os.path.exists(f):
            try:
                return np.unpackbits(np.load(f)["b"]).reshape((self.cs,) * 3) * np.uint8(255)
            except Exception:
                pass
        s = tuple(slice(k * self.cs, (k + 1) * self.cs) for k in c)
        d = None
        for t in range(4):
            try:
                d = np.asarray(self.a[s])
                break
            except Exception:
                if t == 3:
                    raise
        if d.shape != (self.cs,) * 3:
            d = np.pad(d, [(0, self.cs - k) for k in d.shape])
        if f:
            np.savez_compressed(f[:-4] + f".{os.getpid()}.tmp.npz", b=np.packbits(d > 0))
            os.replace(f[:-4] + f".{os.getpid()}.tmp.npz", f)
        return d

    def load(self, blocks):
        """blocks: (n, 3) block coordinates. Loads the missing ones, chunk by chunk."""
        q = np.unique(np.asarray(blocks), axis=0)
        q = q[((q >= 0) & (q < self.index.shape)).all(1)]
        q = q[self.index[tuple(q.T)] < 0]
        if not len(q):
            return 0
        per = self.cs // BS
        by = {}
        for b in q:
            by.setdefault(tuple(int(v) // per for v in b), []).append(b)

        def one(kv):
            c, bs = kv
            d = self._chunk(c)
            for b in bs:
                o = (b - np.array(c) * per) * BS
                x = d[o[0] : o[0] + BS, o[1] : o[1] + BS, o[2] : o[2] + BS]
                if not x.any():
                    self.index[tuple(b)] = 0
                    continue
                with self.lock:
                    k = self.n
                    self.n += 1
                self.pool[k] = x if self.gray else np.packbits(x > 0, axis=-1, bitorder="little")
                self.index[tuple(b)] = k

        list(self.ex.map(one, by.items()))
        return len(q)

    def load_around(self, pts, r):
        """Load every block within r voxels (box) of the zyx points."""
        p = np.unique(np.asarray(pts) // 16, axis=0) * 16 + 8
        k = int(np.ceil((r + 8) / BS))
        o = np.arange(-k, k + 1)
        g = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
        b = np.unique((p // BS).astype(int), axis=0)
        cand = np.unique((b[:, None] + g[None]).reshape(-1, 3), axis=0)
        # keep blocks whose box is really within r of a point
        from scipy.spatial import cKDTree

        d, _ = cKDTree(p).query(cand * BS + BS / 2, p=np.inf)
        return self.load(cand[d <= r + 8 + BS / 2])
