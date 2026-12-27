import sys,numpy as np
p=sys.argv[1]; s=np.load(f'/tmp/b/sh/{p}_sharp.npy'); o=np.load(f'/tmp/b/k841/{p}_old.npy',mmap_mode='r'); n=np.load(f'/tmp/b/k841/{p}_newu8.npy',mmap_mode='r'); print(s.shape,o.shape,n.shape)
L=o.shape[0]; d=(s.shape[0]-L)//2; s=s[d:d+L] if d>0 else s; h=min(s.shape[1],o.shape[1]); w=min(s.shape[2],o.shape[2]); m=np.asarray(o[L//2,:h,:w])>0
for k in range(L): pass
a=s[:,:h,:w][:,m][:,::17]; b=np.asarray(o[:,:h,:w])[:,m][:,::17].astype('f4'); c=np.asarray(n[:,:h,:w])[:,m][:,::17].astype('f4'); print('corr by layer with old',[round(float(np.corrcoef(a[k],b[k])[0,1]),2) for k in range(0,L,4)],'with rebuilt',[round(float(np.corrcoef(a[k],c[k])[0,1]),2) for k in range(0,L,4)])
g=np.polyfit(a.ravel(),c.ravel(),1)[0]; k=c.std()/a.std(); u=np.clip((s-a.mean())*k+c.mean(),0,255).round().astype('u1'); np.save(f'/tmp/b/sh/{p}_sharpu8.npy',u); print('std',a.std(),c.std(),b.std())
