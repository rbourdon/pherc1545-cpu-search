"""ovread.py: argus-v3 for depthscan.py through OpenVINO in bfloat16, about 2.5 times faster on CPUs with AMX (grep amx_bf16 /proc/cpuinfo).
Checked 23 Dec on four tiles of PHerc0175A against the usual torch bf16 run: largest difference 0.008 on a 0-1 scale, r 0.99999.
Once per machine:  uv pip install --python /tmp/vc/env314/bin/python --target /tmp/vc/ovlib openvino; rm -rf /tmp/vc/ovlib/numpy*
                   /tmp/vc/env314/bin/python -I sweeps/PHerc1203/review/ov/mkov.py        (writes /tmp/vc/argus3_logits.xml)
Use:  python -I ovread.py PATCH_DIR --key SCROLL --out OUT_DIR [--keep-stack] [other depthscan.py options]
--keep-stack leaves the levelled 121-layer stack in /tmp/vc/depthscan/<SCROLL>_<patch>/stack.npy (0.8 GB), so close-ups and scan2.py need no second render."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.append("/tmp/vc/ovlib")
import depthscan


def read(a):
    vol, s, out, overlap = a
    import numpy as np, torch, cv2, zoo, inkrun, openvino as ov
    torch.set_num_threads(1); t = time.time()
    if not hasattr(read, "net"):
        read.net = ov.Core().compile_model("/tmp/vc/argus3_logits.xml", "CPU", {"INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": 1, "INFERENCE_PRECISION_HINT": "bf16", "ENABLE_CPU_PINNING": False})
    v = np.load(vol, mmap_mode="r"); c = v.shape[0] // 2 - s; st = np.ascontiguousarray(v[c - 8:c + 9][::-1])
    q = inkrun.run(st, lambda x: torch.from_numpy(read.net(x.numpy())[0]), 17, 256, max(1, int(256 * (1 - overlap))), 1)[0]
    cv2.imwrite(out, (np.clip(q, 0, 1) * 255).round().astype(np.uint8)); return s, round(time.time() - t)


if __name__ == "__main__":
    import ovread
    depthscan.read = ovread.read
    if "--keep-stack" in sys.argv:
        sys.argv.remove("--keep-stack"); rm = os.remove
        os.remove = lambda p, *a, **k: None if str(p).endswith("stack.npy") else rm(p, *a, **k)
    depthscan.main()
