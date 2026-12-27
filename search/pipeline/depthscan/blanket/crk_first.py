"""crk_first.py read W y X0 Z0 i : the fast first pass. Only the two crack nets, on every level, no argus. Run by crk_first.sh, 4 workers, about 10 s a level each. The nets do not care which face is written."""
import sys,os,json,time,numpy as np; sys.path.insert(0,"/tmp/vc/repo/depthscan/blanket"); import blanket as b
import cv2,torch; from fast import load as cl,score
torch.set_num_threads(1); cv2.setNumThreads(1); nets=[cl('syn1'),cl('near2')]; W,N,G=b.W,b.N,12; y0=json.load(open(b.P))['y0']; H=np.load(W+'/H.npy'); S=np.load(W+'/slope.npy',mmap_mode='r'); pap=np.load(W+'/pap.npy'); os.makedirs(W+'/crk',exist_ok=True)
for k in range(len(H)):
    J=f'{W}/ink/{k:04d}.json'
    if os.path.exists(J): continue
    try: os.mkdir(f'{W}/todo/{k}')
    except FileExistsError: continue
    g=k//G*G
    while not os.path.exists(f'{W}/ct/{g}.ok'): time.sleep(.5)
    t=time.time(); M=cv2.resize(b.mask(H[k],S,pap,y0).astype('u1'),(N,N),interpolation=cv2.INTER_NEAREST)>0; cm=round(float(M.sum())*b.PX**2/100,2)
    if M.mean()>.01:
        st=b.stack(np.load(f'{W}/ct/{g}.npy',mmap_mode='r'),json.load(open(f'{W}/ct/{g}.json')),H[k]); M&=st[8]>0; c=np.stack([np.mean(score(st*cv2.dilate(M.astype('u1'),np.ones((33,33),'u1'))[None],z,nets),0) for z in (8,11)]); m=cv2.resize(M.astype('u1'),(480,480),interpolation=cv2.INTER_AREA)
        cv2.imwrite(f'{W}/crk/{k:03d}_0.jpg',st[8],[1,85]); cv2.imwrite(f'{W}/crk/{k:03d}_3.jpg',st[11],[1,85]); np.savez_compressed(f'{W}/crk/{k:03d}.npz',c=(c.clip(0,1)*255).astype('u1')*m)
    json.dump({'cm2':cm},open(J[:-4]+'tmp','w')); os.rename(J[:-4]+'tmp',J); print('cracks level',k,'of',len(H),'cm2',cm,round(time.time()-t),'s',flush=True)
