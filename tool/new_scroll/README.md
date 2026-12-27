# Adding another scroll

`rebuild_sheet.py` works on any scroll whose camera geometry has been measured. The geometry of PHerc1545, PHerc0841 and PHerc1203 is in `../geometry/`. For another BM18 scroll scanned as a pair of spirals (folders `HA` and `TA` under `projections/` in the public bucket) there are two steps. Together they take 20 to 40 minutes on 4 cores and read about 95 GB of the public frames without storing them.

**1. Measure the geometry.** This is the only step that needs the organisers' toolkit, [vc_tomography](https://github.com/ScrollPrize/villa/tree/main/foundation/vc_tomography) (MIT). Build it as its `docs/build.md` says (the CPU build is enough), then:

    VC=/path/to/vc_tomography/.venv/bin ./calibrate.sh PHerc1203 PHerc1203/projections/20250720004030 \
        PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr

The three names are the scroll, its frames and its published volume. Their calibrator finds the lens distortion, the rotation axis, the true rise of the table and the timing of the camera rows from the frames. `measure.py` turns that into the pose of every view and writes `../geometry/PHerc1203.npz`.

**2. Find the published volume in the new frame.** Meshes are drawn on the published volumes, whose own geometry was slightly off, so the two frames drift apart along the scroll (0.27 % in PHerc1545).

    ../venv/bin/python locate.py ../geometry/PHerc1203.npz --sheet SHEET.tifxyz

It rebuilds small blocks at three heights of a traced sheet, looks for each in the published volume, and fits the shift, drift and tilt. Look at what it prints: every place should have a match well above the "next best place", and the fit should leave less than half a voxel. If the two frames lie far apart (they did in PHerc0841, by 18,900 slices), give a first guess with `--guess`.

## When it goes wrong

- **The two spirals share no patches.** The calibrator ends with "0 pairs of scans reconstruct a part of the sample in common", and its solution is then not to be trusted. This happened with PHerc0841. We kept its rotation axis, rise and timing, and took the lens distortion from PHerc1545, which was scanned with the same camera a day later. The check is the sheet itself: the rebuild from the even views must agree with the one from the odd views (`even_against_odd_views` in `settings.json`; 0.98 on PHerc0841), and the rebuilt layers must agree better than the published ones with a sharper scan, where there is one.
- **Other beamlines or scan plans.** The frame size, the file layout and the weights where the two spirals overlap are written for the BM18 9.4 um pairs of 2025. Single spirals and scans from other beamlines are not covered; the organisers' own tools cover more.
