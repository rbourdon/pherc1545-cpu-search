# where in depth does known ink leave any trace? partial correlation of simple raw features with the true ink, given the three readers' sum; null = truth moved by random amounts
import sys,numpy as np,cv2; p=sys.argv[1]; sys.argv=[sys.argv[0],'argus3','old']
src=open('/tmp/s/recipe_score.py').read(); src=src[:src.index('L=lambda p,k,v')]; exec(src)
V=np.load(f'/tmp/b/deep_{p}_old.npy',mmap_mode='r'); ts,m=TT[p]; t=np.roll(ts,fixed(p),(0,1)); L,H,W=V.shape; c=L//2; print(V.shape,t.shape)
R=sum(np.log(np.clip(q,.002,.998)/(1-np.clip(q,.002,.998))) for q in (np.load(f'/tmp/b/k841/{p}_{r}_newu8_reverse.npy').astype('f4') for r in ('argus3','reader4','reader5')))
G=lambda a,s:cv2.GaussianBlur(a,(0,0),s); s0=6; ds=lambda a:G(a.astype('f4'),s0)[::6,::6]; hp=lambda a:a-G(a,60)
T=ds(t); K=[ds(R),ds(np.tanh(R/4)),ds(G(R,20))]; ok=ds(m.astype('f4'))>.99; rng=np.random.default_rng(0)
def resid(y,X): X=np.c_[np.stack([x[ok] for x in X],1),np.ones(ok.sum())]; b=np.linalg.lstsq(X,y[ok],rcond=None)[0]; o=np.zeros_like(y); o[ok]=y[ok]-X@b; return o
T1=hp(T)*ok; T2=resid(T,K)
def cc(a,b): a=a[ok]-a[ok].mean(); b=b[ok]-b[ok].mean(); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
sh=[(int(a),int(b)) for a,b in zip(rng.integers(20,T.shape[0]-20,60),rng.integers(20,T.shape[1]-20,60))]
def z(f,t): x=cc(f,t); n=[cc(f,np.roll(t,s,(0,1))) for s in sh]; return x,(x-np.mean(n))/np.std(n)
print('depth | grey: corr z, given readers corr z | fine texture (energy above .2 c/px): same | mid texture (.06-.2)')
for d in range(-48,49,3):
    a=np.mean([V[c+k].astype('f4') for k in (d-1,d,d+1) if 0<=c+k<L],0); f=[ds(a)]; a1=V[c+d].astype('f4'); e=(a1-G(a1,1.2))**2; e2=(G(a1,1.2)-G(a1,4))**2; w=G(e,25)+1; f+= [np.log(ds(e)+1),np.log(ds(e2)+1)]
    r=[]
    for g in f: g1=resid(hp(g),K); r.append('%+.2f %+5.1f, %+.2f %+5.1f'%(z(hp(g)*ok,T1)+z(g1,T2)))
    print('%+3d | '%d+' | '.join(r),flush=True)
