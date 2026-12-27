# the 2.4 um scan's cube round an old-volume point. sharp.py X Y Z N OUT
import sys,json,urllib.request,numpy as np
from vc_reader.reader import ZarrReader
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/"; T=np.array(json.load(urllib.request.urlopen(B+'transforms/20260319124803-to-20250821151531-r2/fit/transform.json'))['transformation_matrix'])[:3]
X,Y,Z,N=map(int,sys.argv[1:5]); A,t=T[:,:3],T[:,3]; Ai=np.linalg.inv(A); m=N/2+10; C=np.array([[X+a*m,Y+b*m,Z+c*m] for a in(-1,1) for b in(-1,1) for c in(-1,1)],float); q=(C-t)@Ai.T; lo=np.floor(q.min(0)).astype(int)-4; hi=np.ceil(q.max(0)).astype(int)+5; print(lo,hi)
v=ZarrReader.open(B+'volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/0'); print(v.shape,v.dtype); H=np.asarray(v[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]]); print(H.shape,H.mean(),(H==0).mean())
np.savez(sys.argv[5],H=H,Ai=Ai,t=t,lo=lo,c=np.array([X,Y,Z]))
