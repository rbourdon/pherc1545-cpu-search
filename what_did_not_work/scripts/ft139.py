# teach argus-v3 further on known text of PHerc0139 (four sheets it never saw), in the old or the new development; score on a fifth sheet
import sys,os,time,json,numpy as np,torch,cv2,torch.nn.functional as F
sys.path.insert(0,'/mnt/project-files/vesuvius/kit'); sys.path.insert(0,'/tmp/s'); import inkrun; inkrun.BF16=True
arm,seed,steps,lr=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); torch.set_num_threads(int(sys.argv[5])); T0=time.time()
TR=['20260310000000','20260316000000','20260317000000','20260306000000']; rng=np.random.default_rng(seed); torch.manual_seed(seed)
model,D,P=inkrun.build('/tmp/vc/hf/ruiconte__argus-v3/argus-v3.pth'); V={s:np.load(f'/tmp/r139/{s}_{arm}.npy',mmap_mode='r') for s in TR}; T={s:cv2.imread(f'/tmp/r139/{s}_truth.png',0).astype('f4')/255 for s in TR}; st=12-D//2
opt=torch.optim.AdamW(model.parameters(),lr,weight_decay=1e-4); model.train(); run=None
for it in range(steps):
    for g in opt.param_groups: g['lr']=lr*min(1,(it+1)/10)*(1 if it<steps*.6 else max(.05,(steps-it)/(steps*.4)))
    X,Y=[],[]
    while len(X)<4:
        s=TR[rng.integers(4)]; h,w=T[s].shape; y,x=rng.integers(0,h-P),rng.integers(0,w-P); a=np.asarray(V[s][st:st+D,y:y+P,x:x+P])[::-1]; t=T[s][y:y+P,x:x+P]
        if (a>0).mean()<.9: continue
        k=rng.integers(4); a=np.rot90(a,k,(1,2)); t=np.rot90(t,k)
        if rng.random()<.5: a,t=a[:,:,::-1],t[:,::-1]
        X.append(inkrun.robust_norm(np.ascontiguousarray(a))); Y.append(t.copy())
    X=torch.from_numpy(np.stack(X))[:,None]; Y=torch.from_numpy(np.stack(Y))
    with torch.autocast('cpu',dtype=torch.bfloat16): z=model(X)
    if isinstance(z,dict): z=z.get('ink',next(iter(z.values())))
    if isinstance(z,(list,tuple)): z=z[0]
    z=z.float()[:,0]
    if z.shape[-1]!=P: z=F.interpolate(z[:,None],size=(P,P),mode='bilinear')[:,0]
    m=(Y>.6)|(Y<.25); y=(Y>.6).float()*.9+.05; l=F.binary_cross_entropy_with_logits(z,y,reduction='none')[m].mean(); p=torch.sigmoid(z); q=(Y>.6).float(); dice=1-(2*(p*q)[m].sum()+1)/((p+q)[m].sum()+1); l=l+.5*dice
    opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); run=l.item() if run is None else .95*run+.05*l.item()
    if it in(2,) or it%20==19: print(arm,seed,it+1,f'{run:.3f} {time.time()-T0:.0f}s',flush=True)
torch.save(model.state_dict(),f'/tmp/r139/ft_{arm}_{seed}.pt'); model.eval()
for v in ('old','new'):
    pr,n=inkrun.run(np.ascontiguousarray(np.load(f'/tmp/r139/c_{v}.npy')[st:st+D][::-1]),model,D,P,P//2); cv2.imwrite(f'/tmp/r139/ft_{arm}_{seed}_on_{v}.png',(pr*255).astype('u1'))
print(arm,seed,'done',f'{time.time()-T0:.0f}s',flush=True)
