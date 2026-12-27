"""rowscore.py SCAN_DIR...: line test on depth-scan folders (any scroll). For each depth map of each folder, the best
score of a level strip of letter-sized marks with clear strips above and below (the letter-reading thread's rowtest.py,
depthscan/PHerc1545/core_s005/row_z9880/scripts). Prints maps best first: score, tilt, row and col of the strip in the
full-size depth map, mark share in five blocks along the strip, then in the strips above and below.

Reference on PHerc1545: the core row at z 9880 scores 0.25 to 0.29; the best of 767 older maps was 0.257; ordinary maps
stay under 0.13. A high score is only a pointer: PHerc0826's rejected row scores 0.293, residue beside a tear 0.185.
Look at the strip on the raw scan (ct_*.jpg) before believing it."""
import sys, glob, importlib.util
sp = importlib.util.spec_from_file_location("rowtest", "/tmp/vc/repo/depthscan/PHerc1545/core_s005/row_z9880/scripts/rowtest.py")
R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
out = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d.rstrip("/") + "/depth_*.png")):
        r = R.one(f)
        if r: out.append((r[0], "/".join(f.split("/")[-2:])))
out.sort(key=lambda r: -r[0][0])
for b, f in out: print("%.3f tilt %+d  row %d col %d  blocks %s  %s" % (b[0], b[1], b[2], b[3], b[4], f))
