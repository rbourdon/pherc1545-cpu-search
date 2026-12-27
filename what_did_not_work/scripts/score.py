import sys,glob,numpy as np; sys.argv=[sys.argv[0],'argus3','old']+sys.argv[1:]
src=open('/tmp/s/recipe_score.py').read(); src=src[:src.index('L=lambda p,k,v')]; exec(src)
def AP(y,q): o=np.argsort(-q,kind='stable'); y=y[o].astype('f8'); c=np.cumsum(y); pr=c/np.arange(1,len(y)+1); return float((pr*y).sum()/y.sum()),float((c[pr>=.8][-1] if (pr[2000:]>=.8).any() else 0)/y.sum())
p=sys.argv[3]; ts,m=TT[p]; t=np.roll(ts,fixed(p),(0,1)); y=t>.5; u=m&(y|(t<.2)); print('ink share',y[u].mean().round(3)); S={}
for name,f in (('published','/tmp/b/k841/%s_%s_old_reverse.npy'),('rebuilt','/tmp/b/k841/%s_%s_newu8_reverse.npy'))+tuple((k,'/tmp/b/sh/%s_%s_'+k+'_reverse.npy') for k in sys.argv[4].split(',')):
    qs=[]
    for r in ('argus3','reader4','reader5'):
        try: q=np.load(f%(p,r)).astype('f4')
        except FileNotFoundError: continue
        h,w=min(q.shape[0],y.shape[0]),min(q.shape[1],y.shape[1]); q=q[:h,:w]; qs.append(q); U=u[:h,:w]; print('%-12s %-8s AP %.3f found at 80%% right %.2f'%((name,r)+AP(y[:h,:w][U][::7],q[U][::7])),'corr %.3f'%np.corrcoef(q[m[:h,:w]][::23],t[:h,:w][m[:h,:w]][::23])[0,1])
    if len(qs)>1: q=sum(np.log(np.clip(q,.002,.998)/(1-np.clip(q,.002,.998))) for q in qs); print('%-12s %-8s AP %.3f found at 80%% right %.2f'%((name,'sum')+AP(y[:h,:w][U][::7],q[U][::7])))
