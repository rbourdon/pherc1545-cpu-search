# teach a small net to name faint letters put into a scroll's own blank pictures; every lopsided letter has its mirror image or upside-down twin as a decoy class. ltrain.py OUT STEPS NOISEBANK.npy...
import sys,time; sys.path.insert(0,'/tmp/s/sr'); from letters import *; import multiprocessing as mp; cv2.setNumThreads(0)
DEC={k:'mir' for k in ('B','G','E','Z','K','N','R','C')}; DEC.update({k:'rot' for k in ('A','D','T','P','Y','PS','L')}); CL=K+['~'+k for k in DEC]+['none']; NC=len(CL); IX={c:i for i,c in enumerate(CL)}
S_=72; pr=np.array([FREQ[k]**.5 for k in K]); pr/=pr.sum()
def shape(c,rng,h): S=pts(c.strip('~'),rng,h); return turn(S,DEC[c[1:]]) if c[0]=='~' else S
def sample(rng,bank,hard=1.):
    n=bank[rng.integers(len(bank))]; H,W=n.shape
    if H<S_+4 or W<S_+4: n=np.pad(n,((0,max(0,S_+4-H)),(0,max(0,S_+4-W))),constant_values=-1); H,W=n.shape
    for _ in range(20):
        i,j=rng.integers(0,H-S_),rng.integers(0,W-S_); q=n[i:i+S_,j:j+S_]
        if (q>=0).mean()>.7: break
    q=np.rot90(np.clip(q,0,1),rng.integers(4)); q=q[:,::-1] if rng.random()<.5 else q; q=q*rng.uniform(.5,1.2)
    k=K[rng.choice(24,p=pr)]; c='~'+k if (k in DEC and rng.random()<.5) else k; h=40*np.exp(rng.normal(0,.13)); wd=rng.uniform(4.5,11); c0=(36+rng.normal(0,2.2),36+rng.normal(0,2.2)); u=rng.random(); lab=IX[c]; img=None
    if u<.10: lab=IX['none']; img=np.zeros((S_,S_),np.uint8)   # nothing
    elif u<.18:  # stray strokes
        lab=IX['none']; img=np.zeros((S_,S_),np.uint8)
        for _ in range(rng.integers(1,5)): a=rng.uniform(8,64,2); d=rng.normal(0,14,2); b=rng.normal(0,5,2); draw([quad(a-d,a+b,a+d)-36],S_,(36,36),wd,img)
    elif u<.26:  # a letter off centre
        lab=IX['none']; s=rng.choice([-1,1]); img=draw(shape(c,rng,h),S_,(c0[0]+s*rng.uniform(17,30),c0[1]+rng.normal(0,4)) if rng.random()<.6 else (c0[0]+rng.normal(0,8),c0[1]+s*rng.uniform(18,34)),wd)
    else: img=draw(shape(c,rng,h),S_,c0,wd)
    if rng.random()<.75:
        w=WID.get(k,.88)*h/2
        for s in (-1,1):
            if rng.random()<.8: k2=K[rng.choice(24,p=pr)]; w2=WID.get(k2,.88)*h/2; draw(shape('~'+k2 if (c[0]=='~' and k2 in DEC) else k2,rng,h),S_,(c0[0]+s*(w+w2+h*rng.uniform(.08,.35)),c0[1]+rng.normal(0,2)),wd,img)
    A=cv2.GaussianBlur(img.astype('f4')/255,(0,0),rng.uniform(.8,2.2)); vis=np.clip(rng.uniform(.25,1.5)*hard+rng.uniform(.15,.7)*field(rng,S_,rng.uniform(3,8)),0,1.1)   # ink comes and goes along the strokes
    qq=np.clip(q,.01,.985); g=np.log(qq/(1-qq)); g=g+rng.uniform(0,1.6)*field(rng,S_,rng.uniform(2,4)); u2=rng.random()
    if u2<.5: g=g+np.maximum(field(rng,S_,rng.uniform(2.,4.))-rng.uniform(.9,2.),0)*rng.uniform(2,7)   # blotches as in written areas
    g=np.maximum(g,0)*.5+np.minimum(g,0)+A*vis*rng.uniform(4,9)-rng.uniform(0,1); p=1/(1+np.exp(-g*rng.uniform(.8,1.5)))
    p=np.clip((p-.02)/.96,0,1)
    if rng.random()<.35:
        e=int(rng.uniform(2,17)); w=rng.integers(4)
        if w==0: p[:e]=0
        elif w==1: p[S_-e:]=0
        elif w==2: p[:,:e]=0
        else: p[:,S_-e:]=0
    return p.astype('f4'),lab
def work(a):
    seed,n=a; rng=np.random.default_rng(seed); X=np.zeros((n,1,S_,S_),'f4'); Y=np.zeros(n,'i8')
    for i in range(n): X[i,0],Y[i]=sample(rng,BANK)
    return X,Y
def net():
    import torch.nn as nn; cb=lambda a,b:[nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(True)]
    return nn.Sequential(nn.Conv2d(1,32,5,stride=2,padding=2,bias=False),nn.BatchNorm2d(32),nn.ReLU(True),*cb(32,64),*cb(64,64),nn.MaxPool2d(2),*cb(64,128),*cb(128,128),nn.MaxPool2d(2),*cb(128,192),nn.AvgPool2d(3),nn.Flatten(),nn.Dropout(.3),nn.Linear(192*9,256),nn.ReLU(True),nn.Dropout(.3),nn.Linear(256,NC))
if __name__=='__main__':
    BANK=[np.load(f) for f in sys.argv[3:]]; steps=int(sys.argv[2]); import torch,torch.nn.functional as F_
    pool=mp.get_context('fork').Pool(2); torch.set_num_threads(3); torch.manual_seed(0); m=net().to(memory_format=torch.channels_last); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=.02); t0=time.time(); run=0
    val=work((10**9,3000)); vx,vy=map(torch.from_numpy,val)
    gate=__import__('threading').Semaphore(12)
    def feed():
        for s in range(steps): gate.acquire(); yield s,128
    for it,(x,y) in enumerate(pool.imap(work,feed(),chunksize=1)):
        gate.release()
        for g in opt.param_groups: g['lr']=2e-3*min(1,(it+1)/100)*(.5+.5*np.cos(np.pi*it/steps))+1e-6
        m.train()
        with torch.autocast('cpu',dtype=torch.bfloat16): z=m(torch.from_numpy(x).to(memory_format=torch.channels_last))
        l=F_.cross_entropy(z.float(),torch.from_numpy(y),label_smoothing=.02); opt.zero_grad(); l.backward(); opt.step(); run=.98*run+.02*l.item()
        if it%300==299 or it in (20,100):
            m.eval()
            with torch.inference_mode(): z=torch.cat([m(v) for v in vx.split(250)]); print(it+1,'%.0f s loss %.2f val acc %.3f (letters and twins %.3f)'%(time.time()-t0,run,(z.argmax(1)==vy).float().mean(),(z.argmax(1)==vy)[vy<NC-1].float().mean()),flush=True)
            torch.save(m.state_dict(),sys.argv[1])
    pool.terminate()
