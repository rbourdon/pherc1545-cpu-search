# does the finest band hold ink the three readers miss? small net adds to their sum; trained on two pieces, scored on the third. hid.py DATA(new|sharp) ARM(LM|LMF) TESTPIECE SEED STEPS
import sys,time,numpy as np,cv2,torch,torch.nn as nn,torch.nn.functional as F
data,arm,te,seed,steps=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); torch.manual_seed(seed); rng=np.random.default_rng(seed); torch.set_num_threads(int(sys.argv[6]) if len(sys.argv)>6 else 4)
sys.argv=['x','argus3','old']; src=open('/tmp/s/recipe_score.py').read(); src=src[:src.index('L=lambda p,k,v')]; exec(src)
FXD={'k':(-6,-10),'r':(-8,-8),'l':(-10,-8)}
def AP(y,q): o=np.argsort(-q,kind='stable'); y=y[o].astype('f8'); c=np.cumsum(y); pr=c/np.arange(1,len(y)+1); return float((pr*y).sum()/y.sum()),float(c[np.nonzero(pr>=.8)[0][-1]]/y.sum()) if (pr>=.8).any() else 0.
D={}
for p in 'krl':
    ts,m=TT[p]; t=np.roll(ts,FXD[p],(0,1)); R=sum(np.log(np.clip(q,.002,.998)/(1-np.clip(q,.002,.998))) for q in (np.load(f'/tmp/b/k841/{p}_{r}_newu8_reverse.npy').astype('f4') for r in ('argus3','reader4','reader5')))/3
    x=np.load(f'/tmp/b/ft/{p}_{data}.npy'); x=x[:3 if arm=='LMF' else 2]; D[p]=(x.reshape(-1,*x.shape[2:]),R,(t>.5).astype('f4'),(m&((t>.5)|(t<.2))).astype('f4'))
C=D['k'][0].shape[0]
def cb(a,b): return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(8,b),nn.ReLU(True))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.a=nn.Sequential(nn.Dropout2d(.1),cb(C+1,48),cb(48,48)); s.b=nn.Sequential(cb(48,64),cb(64,64)); s.c=nn.Sequential(cb(64,96),cb(96,96)); s.d=nn.Sequential(cb(96,96),cb(96,96)); s.u=cb(192,64); s.o=nn.Conv2d(64,1,1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias); s.g=nn.Parameter(torch.tensor([1.,0.]))
    def forward(s,x,r):
        a=s.a(torch.cat([x,r/4],1)); b=s.b(F.avg_pool2d(a,2)); c=s.c(F.avg_pool2d(b,2)); d=s.d(F.avg_pool2d(c,2)); u=s.u(torch.cat([F.interpolate(d,scale_factor=2.,mode='nearest'),c],1)); return s.g[0]*r+s.g[1]+F.interpolate(s.o(u),scale_factor=4.,mode='bilinear')
net=Net().to(memory_format=torch.channels_last); opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=.02); tr=[p for p in 'krl' if p!=te]; P=192; T0=time.time()
def ev():
    net.eval(); x,r,y,m=D[te]; H,W=r.shape; h,w=H//8*8,W//8*8; o=np.zeros((h,w),'f4')
    with torch.inference_mode(): o=net(torch.from_numpy(x[:,:h,:w].astype('f4'))[None].to(memory_format=torch.channels_last),torch.from_numpy(r[:h,:w])[None,None])[0,0].numpy()
    net.train(); u=m[:h,:w]>0; Y=y[:h,:w]>0; return o,AP(Y[u][::7],o[u][::7]),AP(Y[u][::7],r[:h,:w][u][::7])
for it in range(steps):
    for g in opt.param_groups: g['lr']=3e-3*min(1,(it+1)/30)*(.5+.5*np.cos(np.pi*it/steps))
    X,Rr,Y,M=[],[],[],[]
    for _ in range(6):
        x,r,y,m=D[tr[rng.integers(2)]]; i,j=rng.integers(0,r.shape[0]-P),rng.integers(0,r.shape[1]-P); w=np.s_[i:i+P,j:j+P]; k=int(rng.integers(4)); fl=rng.random()<.5
        g=lambda q:np.ascontiguousarray((lambda z:z[...,::-1] if fl else z)(np.rot90(q,k,(-2,-1)))).astype('f4'); X.append(g(x[(slice(None),)+w])); Rr.append(g(r[w])); Y.append(g(y[w])); M.append(g(m[w]))
    X,Rr,Y,M=torch.from_numpy(np.stack(X)).to(memory_format=torch.channels_last),*(torch.from_numpy(np.stack(q))[:,None] for q in (Rr,Y,M))
    with torch.autocast('cpu',dtype=torch.bfloat16): z=net(X,Rr)
    l=(F.binary_cross_entropy_with_logits(z.float(),Y*.9+.05,reduction='none')*M).sum()/M.sum(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
    if it==9 or it%150==149: print(it+1,'%.3f %.0f s'%(l.item(),time.time()-T0),'held out AP %.3f found %.2f'%ev()[1],flush=True)
o,a,b=ev(); np.save(f'/tmp/b/ft/out_{data}_{arm}_{te}_{seed}.npy',o.astype('f2')); print('RESULT',data,arm,te,seed,'AP %.3f found %.3f'%a,'readers alone %.3f %.3f'%b,flush=True)
