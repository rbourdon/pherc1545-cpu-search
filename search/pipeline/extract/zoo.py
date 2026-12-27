"""Every ink reader we tested, behind one call: logits(load(name), stack, ...).

The stack is uint8 (layers, H, W) with the sheet on layer L//2. Checkpoints are loaded with torch.load(weights_only=True) or safetensors only.
"""
import sys, os
os.environ.setdefault("INK_BF16", "1"); os.environ.setdefault("VILLA_SRC", "/tmp/vc/villa/vesuvius/src")
sys.path.insert(0, os.environ.get("KIT", "/tmp/vc/repo/kit")); sys.path.insert(0, os.environ.get("RV5", "/tmp/vc/rv5/src"))
import numpy as np, torch
import inkrun
HF = os.environ.get("HF_DIR", "/tmp/vc/hf")
CK = {
    "ink9um": "scrollprize__ink_9um/hybrid_3d2d-seed43/step-020000.pth",
    "reader3": "domenicor046__reader-v3/reader-v3.pth",
    "reader4": "domenicor046__reader-v4/reader-v4.pth",
    "argus3": "ruiconte__argus-v3/argus-v3.pth",
    "argus3rot": "sgoutteb__argus-v3-rot/argus-v3-rot.pth",
    "argus3ik": "l1t-w1n__argus-v3-ik-clean/argus-v3-surface-ft_ik_clean_step12000.pth",
    "scantr42": "TequilaYuen__vesuvius-ink-9um-cross-scroll/production/four_scrolls_scan_transfer_seed42.pth",
    "scantr43": "TequilaYuen__vesuvius-ink-9um-cross-scroll/production/four_scrolls_scan_transfer_seed43.pth",
    "scantr44": "TequilaYuen__vesuvius-ink-9um-cross-scroll/production/four_scrolls_scan_transfer_seed44.pth",
    "puhalf": "domenicor046__scribble-pu/reader-pu-deconly-soup50.pth",
    "puhand": "domenicor046__scribble-pu/reader-pu-bhand.pth",
    "peel7": "brettmichaelgreen__vesuvius-3d-ink-wsm-peel/argus_peel_v7_p4phys.pth",
    "reader5": "domenicor046__reader-v5/reader-v5.pt",
}


class Villa:
    """ink_9um-family networks: 17 centre layers, robust norm per tile, Hann blend."""
    def __init__(self, ck, sd=None):
        self.m, self.D, self.P = inkrun.build(ck)
        if sd: self.m.load_state_dict(torch.load(sd, map_location="cpu", weights_only=True))
    def raw(self, st, stride_frac=0.5, batch=2):
        s = st.shape[0] // 2 - self.D // 2
        return inkrun.run(np.ascontiguousarray(st[s:s + self.D]), self.m, self.D, self.P, max(1, int(self.P * stride_frac)), batch)[0]


class V5:
    def __init__(self, ck):
        from reader_v5.network import load_reader
        self.m = load_reader(ck, "cpu"); self.D = 21; self.P = 384
        for k in self.m.modules():               # same numbers, faster on CPU
            if isinstance(k, torch.nn.Conv3d): k.to(memory_format=torch.channels_last_3d)
            if isinstance(k, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)): k.to(memory_format=torch.channels_last)
    def raw(self, st, stride_frac=0.5, batch=2):
        from reader_v5 import infer
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=inkrun.BF16):
            ink, dz = infer._read_once(self.m, infer.centre_layers(st), 1 - stride_frac, batch, "cpu")
        self.dz = dz; return ink


def load(name, sd=None):
    p = f"{HF}/{CK[name]}"
    return V5(p) if name == "reader5" else Villa(p, sd)


def logits(model, vol, shift=0, reverse=False, turns=0, mirrored=False, scale=1.0):
    """vol: uint8 (layers, H, W), sheet on layer L//2. shift: layers to move the reading window along the reading
    direction. turns, mirrored: turn the page by quarter turns / mirror it before reading (undone afterwards)."""
    import cv2
    L = vol.shape[0]; h = model.D // 2; c = L // 2 + (-shift if reverse else shift)
    idx = np.clip(np.arange(c - h, c + h + 1), 0, L - 1); st = vol[idx[::-1]] if reverse else vol[idx]; H, W = st.shape[1:]
    if scale != 1.0:
        size = (round(W * scale), round(H * scale))
        st = np.stack([cv2.resize(np.ascontiguousarray(l), size, interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA) for l in st])
    q = np.rot90(model.raw(np.ascontiguousarray(np.rot90(st[:, :, ::-1] if mirrored else st, turns, axes=(1, 2))), 0.5, 1), -turns)
    q = np.clip(q[:, ::-1] if mirrored else q, 0.002, 0.998); q = np.log(q / (1 - q)).astype(np.float32)
    return cv2.resize(np.ascontiguousarray(q), (W, H), interpolation=cv2.INTER_LINEAR) if scale != 1.0 else np.ascontiguousarray(q)
