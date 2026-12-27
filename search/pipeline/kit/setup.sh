#!/bin/bash
# Set up the CPU-only Herculaneum sweep on a fresh cloud container (about 10 minutes, ~10 GB of disk).
# Everything lands under /tmp/vc. Re-running skips finished steps.
set -euo pipefail
KIT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /tmp/vc/hf /tmp/vc/sw && cd /tmp/vc

# 1. Python 3.14 venv with CPU torch (villa's vesuvius package wants Python 3.14).
if ! /tmp/vc/env314/bin/python -I -c "import torch, zarr, cv2, imagecodecs" 2>/dev/null; then
  [ -x env314/bin/python ] || uv venv -p 3.14 env314
  # uv takes a package from the first index that lists it, and --index comes before --default-index.
  VIRTUAL_ENV=/tmp/vc/env314 uv pip install --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cpu \
    "torch==2.16.0+cpu" torchvision
  VIRTUAL_ENV=/tmp/vc/env314 uv pip install zarr==3.4.2 "numpy<2.6" einops timm tifffile pillow numcodecs huggingface-hub scipy \
    pyyaml cachetools scikit-image opencv-python-headless fsspec aiohttp requests imagecodecs
fi

# 2. villa source, only the vesuvius package, pinned to the commit the kit was tested with.
if [ ! -d /tmp/vc/villa/vesuvius/src ]; then
  git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git /tmp/vc/villa
  git -C /tmp/vc/villa sparse-checkout set vesuvius
  git -C /tmp/vc/villa checkout adbc99aab32a9b3c960b4da54c25d2ccc8247433
fi

# 3. Official VC3D container (build of 2026-05-13), unpacked layer by layer; no Docker daemon needed.
if ! chroot /tmp/vc/vcimg/rootfs /usr/local/bin/vc_grow_seg_from_seed --help >/dev/null 2>&1; then
  bash "$KIT/pull_vc.sh"
  # Some symlinks unpack as small text files that hold their target: turn them back into links.
  cd /tmp/vc/vcimg/rootfs && python3 - <<'EOF'
import os
n = 0
for root in ['usr/lib', 'etc/alternatives', 'usr/local/lib', 'usr/bin']:
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            if os.path.islink(p) or not os.path.isfile(p) or os.path.getsize(p) >= 200: continue
            try: t = open(p, 'rb').read().decode().strip()
            except Exception: continue
            if t.startswith('/') and '\n' not in t and os.path.lexists('.' + t):
                os.remove(p); os.symlink(t, p); n += 1
print('fixed links', n)
EOF
  cat ~/.ccr/ca-bundle.crt >> /tmp/vc/vcimg/rootfs/etc/ssl/certs/ca-certificates.crt 2>/dev/null || true
  mkdir -p /tmp/vc/vcimg/rootfs/work
  cd /tmp/vc
fi

# 4. Model weights (loaded with torch.load(weights_only=True) only).
/tmp/vc/env314/bin/python -I - <<'EOF'
from huggingface_hub import hf_hub_download
for repo, f, d in [("domenicor046/reader-v4", "reader-v4.pth", "domenicor046__reader-v4"),
                   ("ruiconte/argus-v3", "argus-v3.pth", "ruiconte__argus-v3"),
                   ("LimeGS/herculaneum-legibility-proxy-v5", "final.pt", "legib")]:
    print(hf_hub_download(repo, f, local_dir=f"/tmp/vc/hf/{d}"))
EOF
sha256sum /tmp/vc/hf/domenicor046__reader-v4/reader-v4.pth /tmp/vc/hf/ruiconte__argus-v3/argus-v3.pth /tmp/vc/hf/legib/final.pt
echo "setup done"
