# a small cube of PHerc0841 developed on a half-voxel grid, with the frames' repeated spectrum kept (U=2) or not (U=1). gate.py U X Y Z(old) N(voxels) OUT
import sys,os,numpy as np,ctypes; sys.path.insert(0,'/mnt/project-files/vesuvius/redevelop/tools'); from sheetfbp import *
U=int(sys.argv[1]); X,Y,Z,N=map(int,sys.argv[2:6]); lib=f'/tmp/s/sr/sr{U}.so'; f=Recon('0841',lib=lib); s=f.L; s.band.argtypes=[ctypes.c_float]*2
if len(sys.argv)>7: s.band(*map(float,sys.argv[7].split(',')))
n=2*N; g=(np.arange(n)-(n-1)/2)/2; zz,yy,xx=np.meshgrid(g,g,g,indexing='ij'); M=np.concatenate([np.load(f'/mnt/project-files/vesuvius/redevelop/cal0841/match_{z}.npy') for z in (14450,14900,15400)])
i=np.argsort(M[:,2]); dz=np.interp(Z,np.unique(M[:,2]),[np.median(M[M[:,2]==z,4]) for z in np.unique(M[:,2])]); dy,dx=np.median(M[:,5]),np.median(M[:,6]); print('old - new',dz,dy,dx)
v=f.run((xx+X-dx).ravel(),(yy+Y-dy).ravel(),(zz+Z-dz).ravel())[0].reshape(2,n,n,n); np.save(sys.argv[6],v.astype('f4'))
h=v-v.mean((1,2,3),keepdims=True); print('halves corr',(h[0]*h[1]).sum()/np.sqrt((h[0]**2).sum()*(h[1]**2).sum()))
