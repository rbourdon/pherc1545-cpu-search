# lay.py TILE OUT x0:x1:z0:z1 level:offset,... scale [ncol] : ink outline over raw layers on level surfaces (reads raw block itself)
import sys,json,os,re,numpy as np,cv2; from scipy.ndimage import map_coordinates as mc,gaussian_filter as gf; from concurrent.futures import ThreadPoolExecutor
VC='/tmp/vc/repo'; sys.path.insert(0,VC+'/kit'); import sheetgrow as G
t=sys.argv[1]; W='/tmp/vc/blanket/'+t; SW='_y' in t; B0=int(re.search(r'_[xy](\d+)_z',t).group(1)); Z0=int(t.split('_z')[1]); x0,x1,z0,z1=map(int,sys.argv[3].split(':')); L=[tuple(map(int,q.split(':'))) for q in sys.argv[4].split(',')]; s=float(sys.argv[5]); nc=int(sys.argv[6]) if len(sys.argv)>6 else 2
H=np.load(W+'/H.npy',mmap_mode='r'); Z,X=np.mgrid[z0:z1,x0:x1].astype('f4'); up=lambda a:mc(np.asarray(a,'f4'),[(Z-Z0-3.5)/8,(X-B0-3.5)/8],order=1,mode='nearest')
ys={k:up(gf(np.asarray(H[k],'f8'),.7)) for k,_ in L}; a0=int(min(y.min() for y in ys.values()))-12; a1=int(max(y.max() for y in ys.values()))+12
F=f'/tmp/vc/blk/c2/lay_{"s" if SW else ""}{x0}_{x1}_{z0}_{z1}_{a0}_{a1}.npy'
if os.path.exists(F): V=np.load(F)
else:
    v=G.zarr_arr(json.load(open(VC+'/kit/scrolls.json'))[os.environ.get('SCROLL','PHerc1545')]['volume'],0); f=lambda q:np.asarray(v[q:min(q+100,z1),x0:x1,a0:a1]).transpose(0,2,1) if SW else np.asarray(v[q:min(q+100,z1),a0:a1,x0:x1])
    with ThreadPoolExecutor(6) as p: V=np.concatenate(list(p.map(f,range(z0,z1,100))))
    np.save(F,V)
O=[]
for k,d in L:
    y=ys[k]; q,p=np.gradient(gf(y,4)); n=1/np.sqrt(1+p*p+q*q); e=np.mean([mc(V,[Z-z0-(d+j)*q*n,y-a0+(d+j)*n,X-x0-(d+j)*p*n],order=1,mode='nearest') for j in (-.5,.5)],0,dtype='f4') if 0 else mc(V,[Z-z0-d*q*n,y-a0+d*n,X-x0-d*p*n],order=1,mode='nearest').astype('f4')
    e=np.clip((e-20)*1.4,0,255).astype('u1'); e=cv2.cvtColor(cv2.resize(e,None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    for fc,col in (('b',(0,200,255)),('f',(255,220,0))): # yellow = face smaller, blue = face larger
        a=cv2.imread(f'{W}/ink/{k:04d}{fc}.png',0)
        if a is None: continue
        cs,_=cv2.findContours((a[z0-Z0:z1-Z0,x0-B0:x1-B0]>128).astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.polylines(e,[(c.reshape(-1,2)*s).astype('i4') for c in cs],True,col,1)
    cv2.putText(e,f'{k}{d:+d}',(8,30),0,1,(0,255,255),2); O.append(e)
O+=[O[0]*0]*(-len(O)%nc); cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+nc]) for i in range(0,len(O),nc)]),[1,88])
