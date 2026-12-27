import sys,glob,re,numpy as np; sys.argv=[sys.argv[0],'argus3','old']+sys.argv[1:]
src=open('/tmp/s/recipe_score.py').read(); src=src[:src.index('L=lambda p,k,v')]; exec(src)
def AP(y,q): o=np.argsort(-q,kind='stable'); y=y[o].astype('f8'); c=np.cumsum(y); return float((c/np.arange(1,len(y)+1)*y).sum()/y.sum())
p=sys.argv[3]; ts,m=TT[p]; t=np.roll(ts,fixed(p),(0,1)); y=t>.5; u=m&(y|(t<.2)); Q={int(re.findall(r'_(-?\d+)\.npy',f)[0]):np.load(f).astype('f4') for f in glob.glob(f'/tmp/b/deep/{p}_argus3_reverse_*.npy')}; D=sorted(Q); print(D)
b=160; H,W=y.shape; print('all, by depth',' '.join('%d:%.3f'%(d,AP(y[u][::7],Q[d][u][::7])) for d in D if abs(d)<=10)); best=max(D,key=lambda d:AP(y[u][::7],Q[d][u][::7]))
rng=[d for d in D if abs(d)<=8]; O=Q[best].copy(); C=Q[best].copy(); n=0; print('block: best depth (AP) | depth of strongest reading | AP at the fixed depth')
for i in range(0,H-b+1,b):
    r=[]
    for j in range(0,W-b+1,b):
        w=np.s_[i:i+b,j:j+b]; e=u[w]; yy=y[w][e]
        s={d:np.mean(1/(1+np.exp(-Q[d][w]))) for d in rng}; c=max(rng,key=lambda d:s[d]); C[w]=Q[c][w]
        if yy.sum()<800 or (~yy).sum()<800: r.append('   .   '); continue
        a={d:AP(yy[::3],Q[d][w][e][::3]) for d in rng}; k=max(rng,key=lambda d:a[d]); O[w]=Q[k][w]; r.append('%+d(%.2f)|%+d|%.2f'%(k,a[k],c,a[best]))
    print('  '.join(r))
print('fixed',AP(y[u][::7],Q[best][u][::7]),'oracle depth',AP(y[u][::7],O[u][::7]),'strongest depth',AP(y[u][::7],C[u][::7]),'max over -3..3',AP(y[u][::7],np.max([Q[d] for d in D if abs(d-best)<=3],0)[u][::7]),'mean -2..2',AP(y[u][::7],np.mean([Q[d] for d in D if abs(d-best)<=2],0)[u][::7]))
