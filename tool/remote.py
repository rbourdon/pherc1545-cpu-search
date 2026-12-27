"""Reading the public Vesuvius Challenge bucket: byte ranges of files, and boxes of an uncompressed Zarr volume."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import urllib3

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def connections(n=40):
    """A pool of kept-alive https connections; honours HTTPS_PROXY and SSL_CERT_FILE."""
    ca = {"ca_certs": os.environ["SSL_CERT_FILE"]} if os.environ.get("SSL_CERT_FILE") else {}
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    return urllib3.ProxyManager(proxy, maxsize=n, **ca) if proxy else urllib3.PoolManager(maxsize=n, **ca)


def get_range(pool, url, start, length, tries=6):
    """`length` bytes of a file from byte `start`, tried again after a lost connection."""
    for t in range(tries):
        try:
            r = pool.request("GET", url, headers={"Range": f"bytes={start}-{start + length - 1}"},
                             timeout=urllib3.Timeout(20, 60), retries=False)
            if r.status == 206 and len(r.data) == length:
                return r.data
        except urllib3.exceptions.HTTPError:
            pass
        time.sleep(0.5 * 2**t)
    raise RuntimeError(f"could not read {length} bytes at {start} of {url}")


class PublishedVolume:
    """One level of a published volume (Zarr version 2, uint8, chunks not compressed, as in the `-masked.zarr` volumes)."""

    def __init__(self, path, level=0):
        self.url = f"{BUCKET}{path}/{level}"
        self.pool = connections(32)
        meta = json.loads(self.pool.request("GET", self.url + "/.zarray").data)
        if meta["compressor"] is not None or meta["dtype"] != "|u1":
            raise ValueError("only uint8 volumes with uncompressed chunks can be read here")
        self.shape, self.chunks, self.sep = tuple(meta["shape"]), tuple(meta["chunks"]), meta.get("dimension_separator", ".")

    def _chunk(self, index):
        url = f"{self.url}/{self.sep.join(map(str, index))}"
        for t in range(6):
            try:
                r = self.pool.request("GET", url, timeout=urllib3.Timeout(20, 60), retries=False)
                if r.status == 404:
                    return None  # a chunk of zeros is not stored
                if r.status == 200:
                    return np.frombuffer(r.data, np.uint8).reshape(self.chunks)
            except urllib3.exceptions.HTTPError:
                pass
            time.sleep(0.5 * 2**t)
        raise RuntimeError(f"could not read {url}")

    def box(self, lo, hi, threads=24):
        """The voxels lo <= (z, y, x) < hi; places outside the volume are 0."""
        lo, hi, c = np.array(lo), np.array(hi), np.array(self.chunks)
        out = np.zeros(hi - lo, np.uint8)
        a, b = np.maximum(lo, 0) // c, (np.minimum(hi, self.shape) - 1) // c
        todo = [(i, j, k) for i in range(a[0], b[0] + 1) for j in range(a[1], b[1] + 1) for k in range(a[2], b[2] + 1)]

        def place(index):
            data = self._chunk(index)
            if data is None:
                return
            start = np.array(index) * c
            s, e = np.maximum(start, lo), np.minimum(start + c, hi)
            out[tuple(slice(p - q, r - q) for p, q, r in zip(s, lo, e))] = data[tuple(slice(p - q, r - q) for p, q, r in zip(s, start, e))]

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(place, todo))
        return out
