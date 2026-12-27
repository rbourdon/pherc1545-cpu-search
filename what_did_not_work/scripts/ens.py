import sys; P=sys.argv[1]; K=sys.argv[2].split(','); sys.argv=[sys.argv[0],P,'ftnew']; import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/tmp/s/sr/score.py').read())
lo=lambda q:np.log(np.clip(q.astype('f4'),.002,.998)/(1-np.clip(q.astype('f4'),.002,.998)))
h,w=[min(a) for a in zip(*[np.load('/tmp/b/k841/%s_argus3_newu8_reverse.npy'%P,mmap_mode='r').shape,y.shape])]; U=u[:h,:w]; Y=y[:h,:w]
f=lambda n:lo(np.load(n)[:h,:w]); b=[f('/tmp/b/k841/%s_%s_newu8_reverse.npy'%(P,r)) for r in ('argus3','reader4','reader5')]
print(P,'three readers','AP %.3f found %.2f'%AP(Y[U][::7],sum(b)[U][::7]))
for k in K:
    q=f('/tmp/b/sh/%s_argus3_%s_reverse.npy'%(P,k)); print(P,'+',k,'AP %.3f found %.2f'%AP(Y[U][::7],(sum(b)+q)[U][::7]),'| argus+it AP %.3f found %.2f'%AP(Y[U][::7],(b[0]+q)[U][::7]))
