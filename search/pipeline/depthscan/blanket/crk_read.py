"""crk_read.py read W y X0 Z0 i : blanket.py's reading for a machine WITH AMX (bf16), plus the crack nets on every level.
Face: the one that looks at the roll's middle ('b' = smaller before it, 'f' = larger after it), both within 300 voxels of YC (environment, the y of the middle). The other face only under marks.
Extra output, for crackrank.py: crk/NNN.npz (cracks at depths 0 and +3, quarter size) and crk/NNN_0.jpg, NNN_3.jpg (raw layers). 6 to 8 s a level on top of argus."""
import sys,os,json,time,glob,numpy as np; sys.path.insert(0,"/tmp/vc/repo/depthscan/blanket"); import blanket as b
import cv2,torch,inkrun,fastnorm,openvino as ov; from fast import load as cl,score
torch.set_num_threads(1); cv2.setNumThreads(1); inkrun.robust_norm=fastnorm.robust_norm; nets=[cl('syn1'),cl('near2')]; net=ov.Core().compile_model('/tmp/vc/argus3_logits.xml','CPU',{'INFERENCE_NUM_THREADS':1,'NUM_STREAMS':1,'INFERENCE_PRECISION_HINT':'bf16','ENABLE_CPU_PINNING':False}); go=lambda x:torch.from_numpy(net(x.numpy())[0]).float()
W,N,P=b.W,b.N,b.PX; y0=json.load(open(b.P))['y0']; H=np.load(W+'/H.npy'); S=np.load(W+'/slope.npy',mmap_mode='r'); pap=np.load(W+'/pap.npy'); K=len(H); G=12; rng=np.random.default_rng(int(sys.argv[6])); YC=float(os.environ.get('YC',3240)); O={'b':'f','f':'b'}
class Some(b.Keep):
    def __getitem__(s,k): c=s.st[k]; return c if s.m[k[1:]].any() else c*0
rd=lambda st,f,M,C=b.Keep: np.clip(inkrun.run(C(np.ascontiguousarray(st if f=='b' else st[::-1]),M),go,17,256,b.STRIDE,1)[0],0,1)
for k in range(K):
    J=f'{W}/ink/{k:04d}.json'
    if os.path.exists(J): continue
    try: os.mkdir(f'{W}/todo/{k}')
    except FileExistsError: continue
    g=k//G*G
    while not os.path.exists(f'{W}/ct/{g}.ok'): time.sleep(.5)
    t=time.time(); M=cv2.resize(b.mask(H[k],S,pap,y0).astype('u1'),(N,N),interpolation=cv2.INTER_NEAREST)>0; R={'cm2':round(float(M.sum())*P**2/100,2),'b':[],'f':[],'faces':''}
    if M.mean()>.01:
        ym=float(H[k].mean()); F='bf' if abs(ym-YC)<300 else 'b' if ym<YC else 'f'; st=b.stack(np.load(f'{W}/ct/{g}.npy',mmap_mode='r'),json.load(open(f'{W}/ct/{g}.json')),H[k]); M&=st[8]>0; Q={f:rd(st,f,M)*M for f in F}; R['faces']=F
        for f in F: cv2.imwrite(f'{W}/ink/{k:04d}{f}.png',(Q[f]*255).astype('u1'))
        os.makedirs(W+'/crk',exist_ok=True); cr=np.stack([np.mean(score(st*cv2.dilate(M.astype('u1'),np.ones((33,33),'u1'))[None],z,nets),0) for z in (8,11)]); np.savez_compressed(f'{W}/crk/{k:03d}.npz',c=(cr.clip(0,1)*255).astype('u1')); cv2.imwrite(f'{W}/crk/{k:03d}_0.jpg',st[8],[1,85]); cv2.imwrite(f'{W}/crk/{k:03d}_3.jpg',st[11],[1,85])
        for f in F:
            n,L,s,_=cv2.connectedComponentsWithStats((Q[f]>.8).astype('u1')); I=[i for i in range(1,n) if s[i,4]*P**2>=1]
            if not I: continue
            o=Q.get(O[f])
            if o is None: o=rd(st,O[f],np.isin(L,I),Some)*M
            R[f]=b.cores(Q[f],o,M,st,k,H[k],nets,rng)
        if R['b'] or R['f']: cv2.imwrite(f'{W}/ink/{k:04d}.jpg',st[8],[1,88])
    json.dump(R,open(J[:-4]+'tmp','w')); os.rename(J[:-4]+'tmp',J); print('level',k,'of',K,R['faces'],'cm2',R['cm2'],'marks',len(R['b']),len(R['f']),round(time.time()-t),'s',flush=True)
