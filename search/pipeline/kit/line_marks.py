"""line_marks.py SCAN_DIR...: the neighbour rule as numbers, on finished depth scans (needs depth_*.png, ct_*.jpg and fibre.npz, about 15 s a scan on one core).
Lists the letter-size marks of an ink reader that (1) lie where papyrus fibres run across the page within 4 layers of the mark's own depth, (2) hold few holes and little mineral,
(3) have another such mark beside them on the same line and at the same depth (within one step, at most 4 mm away). --all also lists marks without a neighbour.
fib = log2(brightness change down the page / across it), the measure of extract/fibre_test, at the mark. --fib X sets the limit (default 0.10). score = ink level x area of the two marks.
Why 4 layers: on their own mesh the known alpha and upsilon read strongest within 3 layers of the depth where the fibres run most clearly across (+0.26 and +0.37);
one step of a depth scan (12 layers) away the same letters sit on up-and-down fibres. Older scans have no fibre.npz: there fib comes from the picture at that depth only, is marked ~,
and misses real letters (alpha and upsilon gave -0.26 to +0.20 on five meshes), so use --fib -0.3.
Made to sort places for looking at, not to judge them: a listed pair still needs the raw scan and a blind reader. On PHerc1545 s038 the known alpha and upsilon come first of 58 marks,
but the limit 0.10 was set so that they do (alpha +0.11, upsilon +0.31), so that is a fit and not a test."""
import sys,glob,re,os,argparse,numpy as np,cv2,warnings; warnings.simplefilter("ignore"); cv2.setNumThreads(1)
mm=.009362
def fibmap(x,b=50):
    med=np.median(x[x>25][::97]) if (x>25).any() else 1; ok=cv2.erode((x>.45*med).astype("u1"),np.ones((9,9))).astype("f4"); g=cv2.GaussianBlur(np.minimum(x,1.6*med),(0,0),1.5); a=cv2.Sobel(g,5,1,0)**2*ok; c=cv2.Sobel(g,5,0,1)**2*ok; e=a+c; t=np.percentile(e[ok>0][::50],90) if ok.any() else 1; k=np.minimum(1,t/(e+1e-6)); sz=(x.shape[1]//b,x.shape[0]//b)
    r=lambda q:cv2.resize(cv2.blur(q,(250,250)),sz,interpolation=cv2.INTER_AREA); m=np.log2((r(c*k)+1)/(r(a*k)+1)); m[r(ok)<.4]=np.nan; return m,med
def marks(D,T):
    M=[]; Z=np.load(D+"/fibre.npz") if os.path.exists(D+"/fibre.npz") else None
    for f in sorted(glob.glob(D+"/depth_*.png")):
        d=int(re.search(r"depth_([+-]\d+)",f).group(1)); i=cv2.imread(f,0); c=cv2.imread(D+f"/ct_{d:+03d}.jpg",0)
        if i is None or c is None: continue
        if c.shape!=i.shape: c=cv2.resize(c,(i.shape[1],i.shape[0]))
        x=c.astype("f4"); F,med=fibmap(x); V=Z["V"][np.abs(Z["depth"].astype(int)-d)<=4].astype("f4") if Z is not None else F[None]; lay=cv2.GaussianBlur(x,(0,0),3); n,l,st,_=cv2.connectedComponentsWithStats((i>128).astype("u1"))
        for k in range(1,n):
            c0,r0,w,h,a=st[k]; A=a*mm*mm
            if not(.5<A<12 and 1.1<max(w,h)*mm<7): continue
            m=l[r0:r0+h,c0:c0+w]==k; q=np.nanmean(V[:,r0//50:(r0+h)//50+1,c0//50:(c0+w)//50+1],(1,2))
            if not np.isfinite(q).any(): continue
            g=lay[r0:r0+h,c0:c0+w][m]; M.append(dict(d=d,r=r0+h//2,c=c0+w//2,h=h*mm,w=w*mm,A=A,f=float(np.nanmax(q)),hole=float((g<.5*med).mean()),mi=float((x[r0:r0+h,c0:c0+w][m]>245).mean()),ink=float(i[r0:r0+h,c0:c0+w][m].mean()/255)))
    return M
def main():
    p=argparse.ArgumentParser(); p.add_argument("scan",nargs="+"); p.add_argument("--fib",type=float,default=.10); p.add_argument("--all",action="store_true"); a=p.parse_args()
    for D in a.scan:
        D=D.rstrip("/"); M=marks(D,a.fib); G=[q for q in M if q["f"]>a.fib and q["hole"]<.12 and q["mi"]<.05]; P=[]
        for n,q in enumerate(G):
            for s in G[n+1:]:
                if abs(q["d"]-s["d"])>12 or abs(q["r"]-s["r"])*mm>1.2: continue
                gap=abs(q["c"]-s["c"])*mm-(q["w"]+s["w"])/2
                if -.2<gap<4 and .5<max(q["h"],.8)/max(s["h"],.8)<2: P.append((q["ink"]*q["A"]+s["ink"]*s["A"] if min(q["h"],s["h"])>1.2 else .5*(q["ink"]*q["A"]+s["ink"]*s["A"]),q,s))
        name="/".join(D.split("/")[-2:])+("" if os.path.exists(D+"/fibre.npz") else " ~"); print(f"{name}: {len(M)} marks, {len(G)} on across fibres and clean, {len(P)} pairs",flush=True); t=lambda q:f"d{q['d']:+d} r{q['r']} c{q['c']} {q['h']:.1f}x{q['w']:.1f}mm fib{q['f']:+.2f} ink{q['ink']:.2f}"
        for k,q,s in sorted(P,key=lambda e:-e[0])[:12]: print(f"  {k:5.1f}  {t(q)}  |  {t(s)}",flush=True)
        if a.all: [print("   -  ",t(q)) for q in sorted(G,key=lambda q:-q["ink"]*q["A"])[:20]]
if __name__=="__main__": main()
