#!/usr/bin/env bash
# Measure the camera geometry of one more scroll (a BM18 helical pair) and pack it for rebuild_sheet.py. About 20 minutes on 4 cores;
# it reads about 95 GB of the public frames without storing them.
#
#   VC=/path/to/vc_tomography/.venv/bin ./calibrate.sh PHerc1203 PHerc1203/projections/20250720004030 \
#       PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr
#
# This is the only step that needs the organisers' toolkit (github.com/ScrollPrize/villa, foundation/vc_tomography, MIT): its
# calibrator measures the lens distortion, the rotation axis and the timing from the frames themselves.
set -e
scroll=$1; projections=$2; volume=$3; VC=${VC:?set VC to the bin folder of the vc_tomography environment}
here=$(cd "$(dirname "$0")" && pwd); work=${WORK:-$here/work_$scroll}; mkdir -p "$work"
bucket=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
masters=()
for scan in HA TA; do
    name=$(curl -s "$bucket/?list-type=2&delimiter=/&prefix=$projections/$scan/" | grep -o "<Prefix>[^<]*_0001/</Prefix>" | sed 's/<[^>]*>//g' | head -1)
    name=$(basename "$name")
    masters+=("$bucket/$projections/$scan/$name/$name.h5")
    [ -s "$work/$scan.h5" ] || curl -sf -o "$work/$scan.h5" "${masters[-1]}"
done
[ -s "$work/geometry.json" ] || "$VC/vc_tomography_calibration" geometry "${masters[@]}" --out "$work/geometry.json" --cache_dir "$work/cache" --device cpu | tee "$work/geometry.log"
"$VC/python" "$here/measure.py" "$scroll" "$projections" "$volume" "$(basename "${masters[0]}" _HA_0001.h5)" "$work"
echo "now find the published volume: python $here/locate.py $here/../geometry/$scroll.npz --sheet A_TRACED_SHEET.tifxyz"
