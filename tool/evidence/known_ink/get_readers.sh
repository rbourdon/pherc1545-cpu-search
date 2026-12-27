#!/usr/bin/env bash
# The three public ink readers used here, at the versions we tested. They stay in $READERS (about 2 GB with torch); nothing of them
# is copied into this folder. Needs git and uv (https://docs.astral.sh/uv) and about five minutes.
set -euo pipefail
READERS=${READERS:?set READERS to an empty folder}; mkdir -p "$READERS"; cd "$READERS"
uv venv --quiet -p 3.14 env
uv pip install --quiet -p env/bin/python --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cpu "torch==2.16.0+cpu" torchvision
uv pip install --quiet -p env/bin/python "numpy<2.6" einops timm tifffile imagecodecs scipy scikit-image opencv-python-headless pyyaml cachetools huggingface-hub
git clone --quiet --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git   # the organisers' reader code, MIT
git -C villa sparse-checkout set vesuvius && git -C villa checkout --quiet adbc99aab32a9b3c960b4da54c25d2ccc8247433
git clone --quiet https://github.com/DomRusso2/reader-v5.git && git -C reader-v5 checkout --quiet 6b9b3d21120c688786dc6e27746963b84d508aae
env/bin/python -I - <<'P'
import hashlib
from huggingface_hub import hf_hub_download
for repo, name, want in (
    ("domenicor046/reader-v4", "reader-v4.pth", "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"),
    ("ruiconte/argus-v3", "argus-v3.pth", "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
    ("domenicor046/reader-v5", "reader-v5.pt", "f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826"),
):
    path = hf_hub_download(repo, name, local_dir="weights")
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == want, f"{name} has changed since we tested it"
P
