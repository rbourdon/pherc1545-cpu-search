import sys,numpy as np,cv2; from scipy import ndimage as nd
for p in 'krl':
    a=np.load(f'/tmp/b/k841/{p}_new.npy',mmap_mode='r'); print(p,a.shape,a.dtype)
    s=np.load(f'/tmp/b/sh/{p}_sharp.npy') if __import__('os').path.exists(f'/tmp/b/sh/{p}_sharp.npy') else None
    H,W=a.shape[-2:]; L=21; qy=np.fft.fftfreq(H)[:,None]; qx=np.fft.rfftfreq(W)[None]; q=np.sqrt(qy**2+qx**2); S=lambda x:.5-.5*np.cos(np.pi*np.clip(x,0,1)); lo=lambda c:S((c+.03-q)/.06)
    F={'low':lo(.10)*(1-S((.02-q)/.015)),'mid':lo(.26)*(1-lo(.10)),'fine':lo(.50)*(1-lo(.26))}
    for nm,v in (('new',a),('sharp',s)):
        if v is None: continue
        o=np.zeros((3,15,H,W),'f2')
        for i,k in enumerate(range(3,18)):
            x=(v[0,k]+v[1,k] if v.ndim==4 else v[k]).astype('f4'); f=np.fft.rfft2(x-x.mean())
            b=np.clip((q*50).astype(int),0,30); pw=np.bincount(b.ravel(),(abs(f)**2).ravel())/np.maximum(np.bincount(b.ravel()),1); wh=1/np.sqrt(np.interp(q,(np.arange(31)+.5)/50,pw))
            for j,(n,g) in enumerate(F.items()):
                y=np.fft.irfft2(f*g*wh,(H,W)).astype('f4'); sd=np.sqrt(cv2.GaussianBlur(y*y,(0,0),40)); o[j,i]=np.clip(y/(sd+1e-9),-6,6)
        np.save(f'/tmp/b/ft/{p}_{nm}.npy',o); print(nm,o.std((1,2,3)))
