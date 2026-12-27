"""spot.py TILE OUT LEVEL:FACE:x:z ... : raw layers round a hit, every 2 voxels from -4 to +6 of the level towards the far side of the face, ink outline below; one row pair a hit"""
import sys,json,numpy as np,cv2; sys.path[:0]=['/tmp/vc/repo/kit']; import sheetgrow as G; from scipy.ndimage import map_coordinates as mc,gaussian_filter as gf
t=sys.argv[1]; W='/tmp/vc/blanket/'+t; H=np.load(W+'/H.npy',mmap_mode='r'); B0=int(t.split('_x')[1].split('_')[0]); Z0=int(t.split('_z')[1]); v=G.zarr_arr(json.load(open('/tmp/vc/repo/kit/scrolls.json'))['PHerc1545']['volume'],0); q=150; out=[]
for a in sys.argv[3:]:
    k,f,x,z=a.split(':'); k,x,z=int(k),int(float(x))-B0,int(float(z))-Z0; r0,c0=[int(np.clip(u-q,0,1920-2*q)) for u in (z,x)]; h=np.asarray(H[k]).astype('f8'); R,C=np.meshgrid(np.arange(r0,r0+2*q),np.arange(c0,c0+2*q),indexing='ij'); s=lambda A:mc(A,[(R-1.5)/8,(C-1.5)/8],order=1,mode='nearest'); y=s(h); p=s(np.gradient(gf(h,1),axis=1)/8); g=s(np.gradient(gf(h,1),axis=0)/8); n=1/np.sqrt(1+p*p+g*g)
    lo,hi=int(y.min())-14,int(y.max())+15; b=np.asarray(v[Z0+r0-14:Z0+r0+2*q+14,lo:hi,B0+c0-14:B0+c0+2*q+14]); ink=cv2.imread(f'{W}/ink/{k:04d}{f}.png',0)[r0:r0+2*q,c0:c0+2*q]; ct,_=cv2.findContours((ink>128).astype('u1'),0,2); A=[];B=[]
    sg=1 if f=='b' else -1
    for d in (-4,-2,0,2,4,6):
        e=sg*d; i=mc(b,[R-r0+14-e*g*n,y+e*n-lo,C-c0+14-e*p*n],order=1,mode='nearest').astype('f4'); l,m=np.percentile(i,(2,99.5)); i=cv2.cvtColor(np.clip((i-l)/(m-l+1e-3)*255,0,255).astype('u1'),cv2.COLOR_GRAY2BGR); i=cv2.resize(i,(330,330),interpolation=cv2.INTER_CUBIC); w=i.copy(); cv2.drawContours(w,[(c*1.1).astype('i4') for c in ct],-1,(0,220,255),1); cv2.putText(i,f'{d:+d}' if d>-4 else f'{a}',(4,16),0,.5,(0,255,255),1); A.append(i); B.append(w)
    out+=[np.hstack(A),np.hstack(B)]
cv2.imwrite(sys.argv[2],np.vstack(out),[1,88])
