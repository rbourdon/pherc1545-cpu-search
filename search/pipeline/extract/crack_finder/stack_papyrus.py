"""stack_papyrus.py NAME STACK.npy [band ...]: crack finder over a depth scan's stack.npy (render of -60..+60), with the brightness scale set on papyrus only (textured ground), one mask per depth band, so scan holder and air do not dilute it. Bands by default: -30, 0, +30 (each 15 voxels either way). Needs the crack finder folder at CF (default /tmp/vc/crack) and an out/ folder in the current directory; about 1 minute a band on one core."""
import sys,json,time,os
nm,st=sys.argv[1:3]; BA=[int(a) for a in sys.argv[3:]] or [-30,0,30]; sys.argv=['stk.py','out','1']; sys.path.insert(0,'/tmp/vc/crack'); os.environ.setdefault('KIT','/tmp/vc/repo/kit')
exec(open(os.path.join(os.environ.get('CF','/tmp/vc/crack'),'scan2.py')).read().split('if __name__')[0])
torch.set_num_threads(1); t=time.time(); S=np.load(st,mmap_mode='r'); m=S.shape[0]//2; c=cv2.imread(f'/tmp/vc/repo/depthscan/PHerc1545/{nm}/ct_+12.jpg',0)
f=lambda k:np.corrcoef(cv2.resize(np.asarray(S[k]),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA).ravel(),cv2.resize(c,(S.shape[2]//4,S.shape[1]//4),interpolation=cv2.INTER_AREA).ravel())[0,1]
if c is not None and f(m+12)>f(m-12): S=S[::-1]        # layer mid-d for depth d
def okm(d,sz):
    k=m-d; a=np.asarray(S[k-2:k+3]).astype('f4'); g=a.mean(0); lo=a.min(0)>0; b=cv2.GaussianBlur(g*lo,(0,0),3); mu=cv2.blur(g,(41,41)); sd=np.sqrt(np.maximum(cv2.blur(g*g,(41,41))-mu*mu,0)); ok=(b>45)&(sd>9)&lo
    return cv2.erode((cv2.resize(ok.astype('f4'),sz,interpolation=cv2.INTER_AREA)>.9).astype(np.uint8),np.ones((5,5)))>0
for b0 in BA:
    D=[d for d in range(b0-15,b0+16,3) if 4<=m-d<S.shape[0]-4]; V=[np.stack(v) for v in zip(*[score(S,m-d,nets) for d in D])]
    ok=okm(b0,V[0].shape[:0:-1]); Z=zmap(V,ok); B=[b for b in blobs(Z,D) if b[0]>=150][:30]; G=[grain(S,m-b[1],b) for b in B]; F=[fib(S,m-b[1],b) for b in B]; BR=[bright(S,m-b[1],b,V[0][D.index(b[1])]) for b in B]
    o=sorted(range(len(B)),key=lambda i:(G[i]>.02,-B[i][0])); B=[B[i] for i in o]; EX[:]=[(round(G[i],3),round(F[i],2),round(BR[i],3)) for i in o]; views(S,Z,D,B,f'out/{nm}_b{b0:+d}.jpg')
    json.dump(dict(hits=B[:24],grain_fibre=EX[:24]),open(f'out/{nm}_b{b0:+d}.json','w')); print(nm,'band',b0,'papyrus',round(float(ok.mean()*S.shape[1]*S.shape[2]*(9.362e-4)**2),1),'cm2',round(time.time()-t),'s',flush=True)
    for b,e in list(zip(B,EX))[:8]: print('  mass',*b,'grain fibre bright',*e,flush=True)
