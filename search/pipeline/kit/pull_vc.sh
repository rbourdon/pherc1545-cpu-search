#!/bin/bash
# Fetch the VC3D image layers (parallel, resumed on a dropped connection, checked by sha256) and unpack them.
set -e
MAN="${KIT:-$(cd "$(dirname "$0")" && pwd)}/vc_manifest.json"
mkdir -p /tmp/vc/vcimg/blobs && cd /tmp/vc/vcimg
get() {
  h=${1#sha256:}; f=blobs/$h
  for t in 1 2 3 4 5 6 7 8; do
    if [ -s "$f" ]; then
      [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$h" ] && { echo "ok $h $(stat -c %s "$f")"; return 0; }
    fi
    TOK=$(curl -s "https://ghcr.io/token?scope=repository:scrollprize/villa/volume-cartographer:pull" | python3 -c "import sys,json;print(json.load(sys.stdin)['token'])")
    curl -sfL -C - -H "Authorization: Bearer $TOK" -o "$f" "https://ghcr.io/v2/scrollprize/villa/volume-cartographer/blobs/$1" && continue
    rc=$?; [ $rc = 18 ] || [ $rc = 56 ] || [ $rc = 28 ] || rm -f "$f"   # keep the partial file only after a dropped transfer
    sleep $t
  done
  echo "FAILED $h"; return 1
}
export -f get
python3 -c "import json,sys;[print(l['digest']) for l in json.load(open(sys.argv[1]))['layers']]" "$MAN" > layers.txt
awk '!s[$0]++' layers.txt | xargs -P 4 -I{} bash -c 'get {}'
mkdir -p rootfs
for d in $(cat layers.txt); do
  tar -xzf blobs/${d#sha256:} -C rootfs --exclude='dev/*' 2>/dev/null || tar -xf blobs/${d#sha256:} -C rootfs --exclude='dev/*' 2>/dev/null || echo "extract warn $d"
  find rootfs -name '.wh.*' 2>/dev/null | while read w; do b=$(basename "$w"); t="$(dirname "$w")/${b#.wh.}"; rm -rf "$t" "$w"; done
done
echo DONE
