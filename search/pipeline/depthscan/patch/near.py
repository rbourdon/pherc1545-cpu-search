#!/usr/bin/env python3
"""near.py MESH_DIR X Y Z  (python -I): how far the nearest read node of a patch.py mesh lies from the queued mark.
Found by the 483 thread (23 Dec 23:02Z): when the trace drops the papyrus at the start mark or splits in two, patch.py reads the biggest piece
without a warning, so the picture can show a neighbouring stretch and the mark itself is never read. Over about 60 voxels: look at the raw layers on
$WORK/<id>/start (it always sits on the mark) before you judge the place."""
import sys, numpy as np, tifffile as t
d = sys.argv[1].rstrip('/'); q = np.array(sys.argv[2:5], 'f8')
try:
    a = np.stack([t.imread(f'{d}/{c}.tif').astype('f8') for c in 'xyz'], -1); p = a[a[..., 2] > 0]
    r = float(np.sqrt(((p - q) ** 2).sum(1)).min()) if len(p) else -1
except Exception as e:
    print('nearest read node: no mesh to measure (' + type(e).__name__ + '): the place was NOT read, look at the raw layers on start/'); sys.exit(0)
print(f'nearest read node {r:.0f} voxels from the mark' + ('  ** OVER 60: the mark itself was NOT read, look at the raw layers on start/ **' if r > 60 or r < 0 else ''))
