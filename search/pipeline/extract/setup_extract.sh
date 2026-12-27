#!/usr/bin/env bash
# After kit/setup.sh: fetch the two extra readers and Reader V5's code, both at fixed versions. About one minute.
set -euo pipefail
[ -x /tmp/vc/env314/bin/python ] || { echo "run kit/setup.sh first"; exit 1; }
cd /tmp/vc
if [ ! -d rv5 ]; then git clone --quiet https://github.com/DomRusso2/reader-v5.git rv5; fi
git -C rv5 checkout --quiet 6b9b3d21120c688786dc6e27746963b84d508aae
env314/bin/python -I - <<'P'
import hashlib
from huggingface_hub import hf_hub_download
SUM = {"domenicor046/reader-v5": ("reader-v5.pt", "f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826"), "domenicor046/reader-v3": ("reader-v3.pth", "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a")}
for repo, (f, want) in SUM.items():
    p = hf_hub_download(repo, f, local_dir="/tmp/vc/hf/" + repo.replace("/", "__")); got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert got == want, f"{repo}: the file changed since we tested it ({got})"; print("ok", p)
P
