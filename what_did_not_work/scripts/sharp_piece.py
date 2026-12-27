"""the 2.4 um scan of PHerc0841 on a piece's own points: sharp_piece.py MESH OUT Z0 Z1 (env LAYERS, SCROLL=0841, SUB=1 or 2: points per voxel along the page and in depth). Gaussian low-pass set by SIG (old voxels)."""
import sys,os,json,urllib.request
T='/mnt/project-files/vesuvius/redevelop/tools'; sys.path.insert(0,T); src=open(T+'/page.py').read(); src=src[:src.index('# published volume')].replace('__file__',repr(T+'/page.py'))
exec(compile(src,'deep','exec'))
from vc_reader.reader import ZarrReader
import time; SIG=float(os.environ.get('SIG','.35')); B2="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/"; M_=np.array(json.load(urllib.request.urlopen(B2+'transforms/20260319124803-to-20250821151531-r2/fit/transform.json'))['transformation_matrix'])[:3]; Ai=np.linalg.inv(M_[:,:3]); t=M_[:,3]
off=np.array(eval(os.environ.get('OFF','(0,0,0)')),float)  # small correction (z,y,x in old voxels): old point -> point of the sharp scan's frame
V=ZarrReader.open(B2+'volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/1'); print(V.shape,flush=True); o=np.zeros(Q.shape[:3],'f4'); n_=60; t0=time.time()
for a in range(0,Q.shape[1],n_):
    for b in range(0,Q.shape[2],250):
        q=Q[:,a:a+n_,b:b+250].astype('f8')+off[::-1]; s=q.shape[:3]; i=((q.reshape(-1,3)-t)@Ai.T-.5)/2; i=i[:,::-1]; lo=np.floor(i.min(0)).astype(int)-6; hi=np.ceil(i.max(0)).astype(int)+7; v=np.asarray(V[lo[0]:hi[0],lo[1]:hi[1],lo[2]:hi[2]]).astype('f4')
        v=nd.gaussian_filter(v,SIG/.513) if SIG else v; o[:,a:a+n_,b:b+250]=nd.map_coordinates(v,(i-lo).T,order=1,output='f4').reshape(s)
    print(a,'%.0f s'%(time.time()-t0),flush=True)
np.save(out+'_sharp.npy',o)
