#!/bin/bash
# One-time setup of the search on a CPU-only Linux machine: about 10 minutes, about 4 GB.
# Work files, model weights and a link back to this folder all live under /tmp/vc.
# To use another disk, make /tmp/vc a symlink to a folder there before running this.
# Needs git, curl and uv (https://docs.astral.sh/uv/). Re-running skips finished steps.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
command -v uv >/dev/null || { echo "uv is needed: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
mkdir -p /tmp/vc/hf /tmp/vc/crack /tmp/vc/blanket
ln -sfn "$HERE/pipeline" /tmp/vc/repo
cd /tmp/vc

# 1. Python 3.14 with CPU-only torch (the organisers' vesuvius package wants Python 3.14). Versions are pinned.
if ! env314/bin/python -I -c "import torch, zarr, cv2, imagecodecs, scipy" 2>/dev/null; then
  [ -x env314/bin/python ] || uv venv -p 3.14 env314
  # uv takes a package from the first index that lists it, and --index comes before --default-index.
  VIRTUAL_ENV=/tmp/vc/env314 uv pip install --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cpu "torch==2.16.0+cpu" "torchvision==0.29.2+cpu"
  VIRTUAL_ENV=/tmp/vc/env314 uv pip install -r "$HERE/requirements.txt"
fi

# 2. The organisers' villa repository, only its vesuvius package, at the commit this was tested with.
if [ ! -d villa/vesuvius/src ]; then
  git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git villa
  git -C villa sparse-checkout set vesuvius
  git -C villa checkout adbc99aab32a9b3c960b4da54c25d2ccc8247433
fi

# 3. The public ink model argus-v3 (always loaded with weights_only=True).
[ -s hf/ruiconte__argus-v3/argus-v3.pth ] || env314/bin/python -I -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("ruiconte/argus-v3", "argus-v3.pth", local_dir="/tmp/vc/hf/ruiconte__argus-v3"))'

# 4. OpenVINO with argus-v3 converted to it (about a minute), and the two small crack nets.
bash "$HERE/pipeline/depthscan/fast/setup_fast.sh"
cp "$HERE"/pipeline/extract/crack_finder/{fast,net}.py "$HERE"/pipeline/extract/crack_finder/{syn1,near2}.pt /tmp/vc/crack/
echo "setup done"
