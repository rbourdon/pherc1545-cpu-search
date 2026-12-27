#!/bin/bash
# After kit/setup.sh, about 1 minute: OpenVINO in its own folder and argus-v3 converted to it.
set -euo pipefail
cd /tmp/vc; [ -d ovlib/openvino ] || VIRTUAL_ENV=/tmp/vc/env314 uv pip install --target /tmp/vc/ovlib --no-deps openvino==2026.5.1 openvino-telemetry==2026.5.1
[ -f argus3_logits.xml ] || VILLA_SRC=/tmp/vc/villa/vesuvius/src env314/bin/python -I "$(dirname "$(readlink -f "$0")")/mkov.py" | tail -1
