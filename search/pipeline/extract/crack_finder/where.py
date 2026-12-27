import sys,numpy as np,tifffile,os
def rd(p): m=p+("/mesh_full" if os.path.isdir(p+"/mesh_full") else "/mesh"); return np.stack([tifffile.imread(f"{m}/{a}.tif") for a in "xyz"],-1).astype(float)
def vox(p,r,c,d,s=20):              # voxel under stack pixel (r,c) at depth d (+ = towards the written face; render index 30-d runs along +cross(du,dv))
    X=rd(p); i,j=r/s,c/s; i0,j0=int(i),int(j); q=X[i0:i0+2,j0:j0+2]; f=np.array([[(1-i+i0)*(1-j+j0),(1-i+i0)*(j-j0)],[(i-i0)*(1-j+j0),(i-i0)*(j-j0)]])[...,None]; P=(q*f).sum((0,1)); du=X[i0,j0+1]-X[i0,j0]; dv=X[i0+1,j0]-X[i0,j0]; n=np.cross(du,dv); n/=np.linalg.norm(n); return P+n*(-d),n
if __name__=="__main__":
    p,r,c,d=sys.argv[1],*map(float,sys.argv[2:5]); P,n=vox(p,r,c,d); print("x y z",np.round(P).astype(int),"normal",np.round(n,2)); 
    for t,a in(("alpha",(1802,3042,10841)),("upsilon",(1513,2870,10738)),("pi",(1394,2925,10144))): v=np.array(a)-P; print(t,"distance vox",round(np.linalg.norm(v)),"along normal",round(v@n),"in sheet mm",round(np.linalg.norm(v-(v@n)*n)*.00936,1))
