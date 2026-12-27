"""cshift_kit.py STACK.npy SCAN_DIR LEVELLED_MESH INK_DEPTH CRACK_DEPTHS... : the 826 thread's crack_shift test on a kit depth scan.
Needs crk.py's cache (/tmp/vc/sw3/crk/<scan dir name>.npy: crack map x10, quarter size, depths -24..24 step 3 for a 61 layer stack).
For every ink mark of 0.8 mm2 or more at INK_DEPTH (map above .6) it takes the mean crack level inside the outline (max over CRACK_DEPTHS)
and compares it with the same outline at 600 random spots of the sheet away from ink marks. Prints row, col, area, percentile, place."""
import sys,os,numpy as np,cv2,tifffile
from scipy.ndimage import label,find_objects,distance_transform_edt as E
st,O,MS=sys.argv[1:4]; di=int(sys.argv[4]); Ds=list(map(int,sys.argv[5:])); um=9.362
S=np.load(st,mmap_mode='r'); mid=S.shape[0]//2; nm=os.path.basename(O.rstrip('/')); Z=np.load(f'/tmp/vc/sw3/crk/{nm}.npy').astype('f4')/10
D=[d for d in range(-48,49,3) if 4<=mid-d<S.shape[0]-4]; X=np.stack([Z[D.index(d)] for d in Ds])
I=cv2.imread(f'{O}/depth_{di:+03d}.png',0).astype('f4')/255; H,W=I.shape
C=cv2.resize(X.max(0),(X.shape[2]*4,X.shape[1]*4))[:H,:W]; ok=np.asarray(S[mid,:H,:W])>0; safe=E(ok)
R=np.dstack([tifffile.imread(f'{MS}/{k}.tif').astype(float) for k in 'xyz'])
L,k=label(I>.6); rng=np.random.default_rng(0); allm=I>.35
print(nm,'ink',di,'cracks',Ds,'sheet mean',C[ok].mean().round(3),'inside all marks',C[(I>.6)&ok].mean().round(3),'outside',C[~allm&ok].mean().round(3))
out=[]
for q,s in enumerate(find_objects(L),1):
    M=(L[s]==q); A=M.sum()*(um/1000)**2
    if A<.8: continue
    a=C[s][M].mean(); h,w=M.shape; b=[]; t=0
    while len(b)<600 and t<60000:
        t+=1; r,c=rng.integers(0,H-h),rng.integers(0,W-w); K=M[::-1,::rng.choice([1,-1])] if rng.random()<.5 else M
        if ok[r:r+h,c:c+w][K].mean()<.93 or allm[r:r+h,c:c+w][K].mean()>.15: continue
        b.append(C[r:r+h,c:c+w][K].mean())
    rr,cc=np.argwhere(L==q).mean(0); i,j=min(int(rr)//20,R.shape[0]-1),min(int(cc)//20,R.shape[1]-1); b=np.array(b) if b else np.array([np.nan])
    out.append((100*(b<a).mean(),int(rr),int(cc),A,a,np.median(b),len(b),safe[s][M].min(),R[i,j].round().astype(int)))
for p,rr,cc,A,a,md,n,ed,xyz in sorted(out,key=lambda t:-t[0]): print(f'beats {p:5.1f} % of {n}  r {rr} c {cc}  area {A:.1f} mm2  crack {a:.3f} (random median {md:.3f})  edge {ed:.0f} px  at {xyz[0]} {xyz[1]} {xyz[2]}')
