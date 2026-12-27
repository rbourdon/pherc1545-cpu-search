import sys; P=sys.argv[1]; sys.argv=[sys.argv[0],P,'x']; import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/tmp/s/sr/score.py').read())
lo=lambda q:np.log(np.clip(q.astype('f4'),.002,.998)/(1-np.clip(q.astype('f4'),.002,.998)))
R=('argus3','reader4','reader5'); fs={'pub':'/tmp/b/k841/%s_%s_old_reverse.npy','reb':'/tmp/b/k841/%s_%s_newu8_reverse.npy'}; import glob
for g in glob.glob('/tmp/b/sh/%s_argus3_*_reverse.npy'%P):
    k=g.split('argus3_')[1].replace('_reverse.npy','')
    if all(glob.glob('/tmp/b/sh/%s_%s_%s_reverse.npy'%(P,r,k)) for r in R): fs[k]='/tmp/b/sh/%s_%s_'+k+'_reverse.npy'
S={k:[np.load(f%(P,r)) for r in R] for k,f in fs.items()}; h=min([y.shape[0]]+[q.shape[0] for v in S.values() for q in v]); w=min([y.shape[1]]+[q.shape[1] for v in S.values() for q in v]); U=u[:h,:w]; Y=y[:h,:w][U][::7]; S={k:sum(lo(q[:h,:w][U][::7]) for q in v) for k,v in S.items()}
for k in S: print(P,k,'AP %.3f found %.2f'%AP(Y,S[k]))
K=[k for k in S if k!='pub']; print(P,'pub+reb AP %.3f found %.2f'%AP(Y,S['pub']+S['reb'])); [print(P,'reb +',k,'AP %.3f found %.2f'%AP(Y,S['reb']+S[k])) for k in K if k!='reb']
