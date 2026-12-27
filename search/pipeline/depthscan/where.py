"""where.py LEVELLED_MESH_DIR SIDE_PX "name:x,y,z" ... : pixel (row, col) on a depth scan's maps of scroll places.
Uses the levelled mesh the depth scan leaves in its work folder; prints the distance of the nearest node in voxels."""
import sys, json, numpy as np, tifffile
d=sys.argv[1]; side=int(sys.argv[2])
X,Y,Z=(tifffile.imread(f"{d}/{c}.tif").astype(np.float32) for c in "xyz"); ok=np.isfinite(X)&(Z>0)
sc=side/X.shape[0]
for a in sys.argv[3:]:
    nm,p=a.split(":"); x,y,z=(float(v) for v in p.split(","))
    D=np.where(ok,(X-x)**2+(Y-y)**2+(Z-z)**2,1e12); i=np.unravel_index(D.argmin(),D.shape)
    print(f"{nm:10s} row {i[0]*sc:6.0f} col {i[1]*sc:6.0f}  off {D[i]**.5:5.1f} vx  node {i}  mesh {X.shape}")
