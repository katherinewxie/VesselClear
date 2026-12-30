import sys,csv,numpy as np,tifffile
from scipy import ndimage as nd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='/Users/xhx/Desktop/Vessel_samples_C57_WT_KO_3D_neuTube/'
N=[('WT4_cd31_red_3','WT_4_cd31_c57_image3_manual'),('WT4_cd31_red_4','WT_4_cd31_c57_image4manul'),('WT4_cd31_red_5','WT_4_cd31_c57_image5manul'),('rhojko_CD31_1_Position1','KO_cd31_1_p1l'),('rhojko_CD31_1_Position4','ko_cd31_1_p4'),('rhojko2_CD31_1_Position6','KO2_cd31_6_manual')]
t,s=N[int(sys.argv[1])]; a=tifffile.imread(D+t+'.tif')[:70]; d=np.loadtxt(D+s+'.swc'); Z=len(a)
h=a.reshape(Z,512,2,512,2).mean((2,4)).astype(np.float32)
B=nd.gaussian_filter(h,(0,2.5,2.5))-nd.gaussian_filter(h,(0,7,7)); B/=np.sqrt(nd.gaussian_filter(B**2,(1,40,40)))+.3; B=np.clip(B,-3,3)
# rod direction: search in-plane angle and slant; score = strength of structures persisting along the slant through 9 slices
def resp(vx,vy,BB,zs,m=4,pc=25):
    out=[]
    for z in zs:
        st=[nd.shift(BB[min(max(z+k,0),Z-1)],(-k*vy/f,-k*vx/f),order=1,mode='nearest') for k in range(-m,m+1)]
        out.append(np.sort(np.array(st),0)[2])   # 3rd lowest of 9
    return np.array(out)
f=8; B4=B.reshape(Z,128,4,128,4).mean((2,4)); zs=range(4,28,4); G=[]
for sl in (-24,-20,-17,-14,-11,-8,8,11,14,17,20,24):
    for an in range(-40,41,8):
        vx,vy=sl*np.cos(np.radians(an)),sl*np.sin(np.radians(an)); q=resp(vx,vy,B4,zs); G.append((float((q>.6).mean()*100),sl,an))
G.sort(reverse=True); b0=G[0]; mir=[g_[0] for g_ in G if g_[1]*b0[1]<0]
print(t,'| best % ,slant px/slice, angle:',G[:4],'| opposite slant best',round(max(mir),2),flush=True)
sl,an=b0[1:]; rods=b0[0]>2*max(mir) and b0[0]>.5
if not rods: sl,an=14,0; print('  no consistent rods: KO-like direction used as control')
vx,vy=sl*np.cos(np.radians(an)),sl*np.sin(np.radians(an)); f=2
R=resp(vx,vy,B,range(Z)); Q=resp(-vx,vy,B,range(2,40,3)); T=max(.5,float(np.percentile(Q,99.5))); print('  thr',round(T,2),'rod area %',round(100*float((R[2:40]>T).mean()),2),'opposite',round(100*float((Q>T).mean()),2))
fig,ax=plt.subplots(1,3,figsize=(24,8))
for q,z in zip(ax,(4,14,24)):
    q.imshow(h[z],cmap='gray',vmin=np.percentile(h[z],2),vmax=np.percentile(h[z],99.5)); q.axis('off'); q.set_title(f'{t} slice {z+1}')
    if (R[z]>T).any(): q.contour(R[z]>T,[.5],colors='lime',linewidths=1)
plt.tight_layout(); plt.savefig(f'rodmask{sys.argv[1]}.png',dpi=45)
ix={int(r[0]):k for k,r in enumerate(d)}; ch={}
for r in d: ch[int(r[6])]=ch.get(int(r[6]),0)+1
br={};P=[];U=[];I=[];K=[]
for k,r in enumerate(d):
    q=int(r[6])
    if q not in ix: br[k]=k; continue
    j=ix[q]; br[k]=k if ch[q]!=1 or int(d[j,6]) not in ix else br[j]; v=r[2:5]-d[j,2:5]; L=np.linalg.norm(v); n=max(1,round(L))
    for u in (np.arange(n)+.5)/n: P.append(d[j,2:5]+u*v);K.append(k);I.append(br[k])
P=np.array(P);K=np.array(K);I=np.array(I); g=nd.gaussian_filter(a,(.7,1,1),output=np.float32)
r=np.array([vx,vy])/np.hypot(vx,vy); nrm=np.array([-r[1],r[0]])
def flag(dx,dy):
    out=np.zeros(len(P),bool); thin=np.zeros(len(P)); X=P+[dx,dy,0]
    on=nd.map_coordinates(R,[X[:,2],(X[:,1]-.5)/2,(X[:,0]-.5)/2],order=1,mode='reflect')>T
    ff=lambda o:nd.map_coordinates(g,[X[:,2],X[:,1]+o*nrm[1],X[:,0]+o*nrm[0]],order=1,mode='reflect')
    core=np.max([ff(o) for o in(-2,-1,0,1,2)],0); side=(np.mean([ff(o) for o in(5,6,7)],0)+np.mean([ff(o) for o in(-5,-6,-7)],0))/2; base=(np.mean([ff(o) for o in(16,19)],0)+np.mean([ff(o) for o in(-16,-19)],0))/2
    for b in np.unique(I):
        m=np.where(I==b)[0]
        if len(m)<25: continue
        q=P[m,:2]; e=np.array([q[min(i+8,len(m)-1)]-q[max(i-8,0)] for i in range(len(m))]); al=abs(e@r)/(np.linalg.norm(e,axis=1)+1e-6)>np.cos(np.radians(20))
        ok=nd.binary_closing(np.pad(on[m]&al,6),np.ones(7))[6:-6]; lb,n=nd.label(ok)
        for i in range(1,n+1):
            w=m[lb==i]
            if len(w)>=25: out[w]=True; thin[w]=np.median(core[w]-side[w])/max(1,np.median(core[w]-base[w]))
    return out,thin
F,H=flag(0,0); rng=np.random.default_rng(1); ct=[]
for _ in range(5): A=rng.uniform(0,6.283);G=rng.uniform(40,90); ct.append(100*flag(G*np.cos(A),G*np.sin(A))[0].mean())
seg=[];i=0
while i<len(F):
    if F[i]:
        j=i
        while j+1<len(F) and F[j+1] and I[j+1]==I[i] and H[j+1]==H[i]: j+=1
        if j-i>=20: seg.append((i,j,H[i]))
        i=j
    i+=1
L=sum(j-i+1 for i,j,_ in seg); wide=sum(j-i+1 for i,j,q in seg if q<.5)
print(f'  FLAGGED segments {len(seg)}, {L} vox = {100*L/len(P):.1f}% of trace; no thin core (likely follicle) {wide} = {100*wide/len(P):.1f}% in {sum(q<.5 for *_,q in seg)} segs; shifted-trace control % {np.round(ct,1).tolist()}',flush=True)
np.savez(f'rod{sys.argv[1]}.npz',P=P,seg=np.array(seg,float).reshape(-1,3),K=K,v=[vx,vy])
if seg:
    seg.sort(key=lambda q:q[0]-q[1]); pick=seg[:6]+[seg[i] for i in np.linspace(6,len(seg)-1,6).astype(int)] if len(seg)>12 else seg
    fig,ax=plt.subplots(4,6,figsize=(24,16))
    for q in ax.flat:q.axis('off')
    for n,(i,j,th) in enumerate(pick):
        w=P[i:j+1]; x,y,z=w.mean(0); z0,z1=max(0,int(w[:,2].min())-1),int(w[:,2].max())+2; x0,y0=int(np.clip(x-80,0,864)),int(np.clip(y-80,0,864)); im=g[z0:z1,y0:y0+160,x0:x0+160].max(0)
        m=(P[:,2]>=z0-1)&(P[:,2]<=z1)&(abs(P[:,0]-x0-80)<80)&(abs(P[:,1]-y0-80)<80)
        for o in(0,1):
            q=ax[(n//6)*2+o,n%6]; q.imshow(im,cmap='gray',vmin=np.percentile(im,2),vmax=np.percentile(im,99.5))
            if o: q.plot(P[m,0]-x0,P[m,1]-y0,'c.',ms=2); q.plot(w[:,0]-x0,w[:,1]-y0,'.',color='red' if th<.5 else 'orange',ms=4)
            q.set_xlim(0,160);q.set_ylim(160,0); q.set_title(f'z {z0+1}-{z1} len {j-i+1} thin {th:.2f}',fontsize=13)
    plt.tight_layout(); plt.savefig(f'rod{sys.argv[1]}.png',dpi=50)
