import sys,numpy as np,tifffile
from scipy import ndimage as nd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='/Users/xhx/Desktop/Vessel_samples_C57_WT_KO_3D_neuTube/'
n=int(sys.argv[1]); t={3:'rhojko_CD31_1_Position1',4:'rhojko_CD31_1_Position4',5:'rhojko2_CD31_1_Position6'}[n]
a=tifffile.imread(D+t+'.tif'); q=np.load(f'rod{n}.npz'); P,K,v=q['P'],q['K'],q['v']; g=nd.gaussian_filter(a,(.7,1,1),output=np.float32)
r=v/np.hypot(*v); nr=np.array([-r[1],r[0]])
# split into continuous chains, then maximal runs within 25 deg of rod direction
br=np.r_[0,np.where(np.linalg.norm(np.diff(P,axis=0),axis=1)>4)[0]+1,len(P)]; C=[]
for s,e in zip(br[:-1],br[1:]):
    if e-s<25: continue
    W=P[s:e]; i=np.arange(e-s); d=W[np.minimum(i+8,e-s-1),:2]-W[np.maximum(i-8,0),:2]; al=abs(d@r)/(np.linalg.norm(d,axis=1)+1e-6)>np.cos(np.radians(25))
    lb,m=nd.label(al)
    for k in range(1,m+1):
        w=np.where(lb==k)[0]
        if len(w)>=30: C.append((s+w[0],s+w[-1]+1))
out=[]
for s,e in C:
    W=P[s:e]; c=W-W.mean(0); u=np.linalg.svd(c[:,:2],full_matrices=False)[2][0]; dev=np.sqrt(((c[:,:2]-np.outer(c[:,:2]@u,u))**2).mean()); nn=np.array([-u[1],u[0]])
    f=lambda o:nd.map_coordinates(g,[W[:,2],W[:,1]+o*nn[1],W[:,0]+o*nn[0]],order=1,mode='reflect')
    pr=np.array([f(o) for o in range(-20,21)]); mid=pr[14:27].mean(0); base=np.minimum(pr[:4].mean(0),pr[-4:].mean(0)); ct=max(3,np.median(mid-base))
    rough=np.median(np.abs(pr[16:25]-nd.gaussian_filter(pr[16:25],(2.5,5))))/ct   # grain relative to contrast
    out.append((rough+.08*dev,s,e,dev,rough,ct))
out.sort(); print(t,'parallel runs',len(out),'length',sum(o[2]-o[1] for o in out),'of',len(P),flush=True); np.save(f'cand{n}.npy',np.array(out))
M=48; fig=plt.figure(figsize=(18,26))
for i,(sc,s,e,dev,ro,ct) in enumerate(out[:M]):
    W=P[s:e]; x,y,z=W[len(W)//2]; h=60; x0,y0=int(np.clip(x-h,0,1024-2*h)),int(np.clip(y-h,0,1024-2*h)); near=W[(abs(W[:,0]-x)<h)&(abs(W[:,1]-y)<h)]; z0,z1=int(max(0,near[:,2].min())),int(near[:,2].max())+2
    im=g[z0:z1,y0:y0+2*h,x0:x0+2*h].max(0)
    for o in(0,1):
        ax=fig.add_axes([(i%8)/8+.002,1-((i//8)*2+o+1)/12+.001,.121,.0745]); ax.imshow(im,cmap='gray',vmin=np.percentile(im,2),vmax=np.percentile(im,99.6),aspect='auto')
        if o: ax.plot(W[:,0]-x0,W[:,1]-y0,'r-',lw=1)
        else: ax.set_title(f'#{i} L{e-s} z{z0+1}-{z1}',fontsize=11,pad=1)
        ax.set_xlim(0,2*h);ax.set_ylim(2*h,0);ax.axis('off')
plt.savefig(f'cand{n}.png',dpi=72)
