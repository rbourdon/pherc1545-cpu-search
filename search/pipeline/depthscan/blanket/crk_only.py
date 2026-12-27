"""crk_only.py read W y X0 Z0 K0 K1 : crack nets on levels K0 to K1-1 of a tile that argus has already read (adds crk/ for crackrank.py). One core, about 12 s a level. Fetches its own raw blocks."""
import sys,os,json,time,numpy as np; sys.path.insert(0,"/tmp/vc/repo/depthscan/blanket"); import blanket as b
import cv2,torch; from fast import load as cl,score
torch.set_num_threads(1); cv2.setNumThreads(1); nets=[cl('syn1'),cl('near2')]; W,N=b.W,b.N; p=json.load(open(b.P)); H=np.load(W+'/H.npy'); S=np.load(W+'/slope.npy',mmap_mode='r'); pap=np.load(W+'/pap.npy'); k0,k1=int(sys.argv[6]),min(len(H),int(sys.argv[7])); os.makedirs(W+'/crk',exist_ok=True); ct=f'{W}/ct_crk{k0}.npy'
for g in range(k0,k1,6):
    ks=[k for k in range(g,min(k1,g+6)) if not os.path.exists(f'{W}/crk/{k:03d}.npz')]
    if not ks: continue
    h=H[g:g+6]; a0=max(int(h.min())-14,p['y0']-40); a1=min(int(h.max())+16,p['y1']+40); b.load(b.Z0,b.Z0+N,a0,a1,b.B0,b.B0+N,ct); V=np.load(ct,mmap_mode='r')
    for k in ks:
        t=time.time(); M=cv2.resize(b.mask(H[k],S,pap,p['y0']).astype('u1'),(N,N),interpolation=cv2.INTER_NEAREST)>0
        if M.mean()<.01: continue
        st=b.stack(V,a0,H[k]); M&=st[8]>0; c=np.stack([np.mean(score(st*cv2.dilate(M.astype('u1'),np.ones((33,33),'u1'))[None],z,nets),0) for z in (8,11)]); cv2.imwrite(f'{W}/crk/{k:03d}_0.jpg',st[8],[1,85]); cv2.imwrite(f'{W}/crk/{k:03d}_3.jpg',st[11],[1,85]); np.savez_compressed(f'{W}/crk/{k:03d}.npz',c=(c.clip(0,1)*255).astype('u1')); print('cracks level',k,round(time.time()-t),'s',flush=True)
os.path.exists(ct) and os.remove(ct)
