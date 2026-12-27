"""px2xyz.py LEVELLED_MESH_DIR SIDE_PX "name:row,col" ... : scroll place (x, y, z) of a pixel on a depth scan's maps."""
import sys, numpy as np, tifffile
from scipy import ndimage
d=sys.argv[1]; side=int(sys.argv[2])
M=[tifffile.imread(f"{d}/{c}.tif").astype(np.float32) for c in "xyz"]; sc=side/M[0].shape[0]
for a in sys.argv[3:]:
    nm,p=a.split(":"); r,c=(float(v)/sc for v in p.split(","))
    v=[float(ndimage.map_coordinates(m,[[r],[c]],order=1)[0]) for m in M]
    print(f"{nm:10s} x {v[0]:6.0f} y {v[1]:6.0f} z {v[2]:6.0f}")
