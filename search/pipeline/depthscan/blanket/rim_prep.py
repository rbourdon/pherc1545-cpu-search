# prep.py TILE_DIR Y0 Z0 LEVEL ya yb za zb NAME : turn one level of a rim tile (read with the axes swapped, x = f(y, z)) into a mesh and a raw block
# in ROTATED coordinates x' = y, y' = C - x, z' = z, so that depthscan/onface/onface.py (written for sheets that lie flat) can be used unchanged.
# The written side of a sheet in the right-hand bend looks to smaller x (the roll's middle), which is larger y' : YSIGN = +1.
import sys, os, json
VC='/tmp/vc/repo'; sys.path[:0]=[VC+'/kit']; os.environ.setdefault('KIT',VC+'/kit')
import numpy as np, tifffile as t, sheetgrow as G
from concurrent.futures import ThreadPoolExecutor as TP
W,Y0,Z0,L,ya,yb,za,zb,name=sys.argv[1],*map(int,sys.argv[2:9]),sys.argv[9]; H=np.load(W+'/H.npy'); O='/tmp/vc/sw3/rimface/'+name+'/'; os.makedirs(O+'mesh',exist_ok=True)
yi=np.arange(H.shape[2]); zi=np.arange(H.shape[1]); Y=Y0+8*yi+4; Z=Z0+8*zi+4; sy=(Y>=ya)&(Y<yb); sz=(Z>=za)&(Z<zb); h=H[L][np.ix_(sz,sy)].astype('f4'); print('level',L,'nodes',h.shape,'x from',h.min().round(),'to',h.max().round())
xa=int(h.min())-60; xb=int(h.max())+60; C=xb-1; ya2,yb2,za2,zb2=ya-40,yb+40,za-40,zb+40
v=G.zarr_arr(json.load(open(VC+'/kit/scrolls.json'))[os.environ.get('SCROLL','PHerc1545')]['volume'],0)
B=np.zeros((zb2-za2,yb2-ya2,xb-xa),'u1'); step=128; jobs=[(z,y) for z in range(za2,zb2,step) for y in range(ya2,yb2,step)]
def f(j): z,y=j; B[z-za2:z-za2+step,y-ya2:y-ya2+step]=v[z:min(z+step,zb2),y:min(y+step,yb2),xa:xb]
with TP(8) as p: list(p.map(f,jobs))
np.save(O+'raw_rot.npy',np.ascontiguousarray(B.transpose(0,2,1)[:,::-1,:])); zz,yy=np.meshgrid(Z[sz],Y[sy],indexing='ij')
for c,a in zip('xyz',(yy,C-h,zz)): t.imwrite(O+f'mesh/{c}.tif',a.astype('f4'))
json.dump(dict(C=C,xa=xa,xb=xb,ya=ya2,za=za2,level=L,note="x' = y, y' = C - x, z' = z"),open(O+'rot.json','w')); print('RAW_O',f'{za2},0,{ya2}','C',C,'block',B.shape)
