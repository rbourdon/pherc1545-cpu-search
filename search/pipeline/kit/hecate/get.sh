#!/bin/bash
# Fetch the two official Hecate checkpoints (MIT, huggingface.co/scrollprize/hecate) into /tmp/vc/hf/hecate and check them.
set -e; mkdir -p /tmp/vc/hf/hecate; cd /tmp/vc/hf/hecate
for m in 2.4um 9.6um; do [ -f hecate_$m.pth ] || curl -fsL https://huggingface.co/scrollprize/hecate/resolve/main/hecate_$m.pth -o hecate_$m.pth & done; wait
sha256sum -c <<S
fa2de3827ebd247ff2d33df1b6f899ea79d5269036cf16765997c62f0e9988c7  hecate_2.4um.pth
809f4f10f7cb7afa19b4bee0f7d2ab31edd7e11b664f9f210cc9c17f22fcfe5d  hecate_9.6um.pth
S
