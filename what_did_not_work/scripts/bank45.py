# 1545's own pictures at 69.1 um a pixel: backs (no writing there) as noise, fronts to search
import sys,glob,os,numpy as np,cv2
def small(f,real):
    q=np.load(f).astype('f4'); r=np.load(real) if os.path.exists(real) else q>0; z=9.362/69.1; h,w=round(q.shape[0]*z),round(q.shape[1]*z); a=cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA); ok=cv2.resize(r.astype('f4'),(w,h),interpolation=cv2.INTER_AREA)>.95; fl=.02; a=np.clip((a-fl)/(1-fl),0,1); a[~ok]=-1; return a
if __name__=='__main__':
    n=0
    for d,t in (('forward','back'),('reverse','front')):
        for f in sorted(glob.glob(f'/tmp/b/three/*_argus3_newu8_{d}.npy')):
            p=os.path.basename(f).replace(f'_argus3_newu8_{d}.npy',''); a=small(f,f'/tmp/b/three/{p}_real.npy'); np.save(f'/tmp/ltr/m45/{t}_{p}.npy',a); n+=1
            if d=='forward': print(t,p,a.shape,'bright %.3f'%(a>.5).mean(),'ok %.2f'%(a>=0).mean())
    print(n)
