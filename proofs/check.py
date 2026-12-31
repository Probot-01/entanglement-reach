"""Numeric check of the ranking theorem (PROOF.md). No circuit training here; part 3 reads the circuits already trained in ../step2/a."""
import numpy as np, itertools, glob, pandas as pd
from scipy.linalg import eigh
rng=np.random.default_rng(1); N=6
g,w=np.polynomial.hermite_e.hermegauss(80); w=w/w.sum(); at=lambda x:2*np.arctan(x)
B1=lambda x:np.stack([np.ones_like(x),np.cos(at(x)),np.sin(at(x))],-1)
def feats(X,K):
    B=B1(X); out=[np.ones(len(X))]
    for b in range(0,N,K):
        for c in itertools.product(range(3),repeat=K):
            if any(c): out.append(np.prod([B[:,b+i,c[i]] for i in range(K)],0))
    return np.stack(out,1)
# 1. nu: smallest variance ratio of a centred one-input function, N(0,1) -> N(m,s^2)
def nu(m,s):
    P=B1(g)[:,1:]; Q=B1(m+s*g)[:,1:]; c=lambda M:(M*w[:,None]).T@M-np.outer(w@M,w@M); return eigh(c(Q),c(P),eigvals_only=True)[0]
# 2. exact expected shifted error of least squares given the inputs, K=1,2,3,6 -- is the best K always the smallest that covers k once n passes n0?
SH={'none':(0,1,0),'mean .5':(.5,1,0),'mean 1':(1,1,0),'mean 1.5':(1.5,1,0),'mean 2':(2,1,0),'spread x1.5':(0,1.5,0),'spread x.5':(0,.5,0),'mean 1 spread x.7':(1,.7,0),'correlated .6':(0,1,.6),'correlated .9':(0,1,.9)}
sig=.5; T=4000; cover={1:{1,2,3,6},2:{2,3,6},3:{3,6}}; res=[]; lev=0
for n in (60,100,200,400,1000,2000):
  for rep in range(5):
    X=rng.normal(size=(n,N)); F={K:feats(X,K) for K in (1,2,3,6)}; use=[K for K in F if F[K].shape[1]<.6*n]; inv={K:np.linalg.pinv(F[K]) for K in use}
    for nm,(m,s,r) in SH.items():
        Z=np.sqrt(1-r)*rng.normal(size=(T,N))+np.sqrt(r)*rng.normal(size=(T,1)); Xt=m*rng.choice([-1,1],N)+s*Z; Ft={K:feats(Xt,K) for K in use}; V={K:sig**2*((Ft[K]@inv[K])**2).sum(1) for K in use}
        for a,b in ((1,2),(1,3),(1,6),(2,6),(3,6)):
            if a in use and b in use: lev=min(lev,(V[b]-V[a]).min())
        for k in (1,2,3):
            c=rng.normal(size=8); f=lambda M:(np.sin(at(M))@c[:6] if k==1 else c[6]*np.prod(np.sin(at(M[:,:k])),1)+c[7]*np.prod(np.sin(at(M[:,3:3+k] if k==3 else M[:,4:6])),1)); sd=f(rng.normal(size=(20000,N))).std(); y,yt=f(X)/sd,f(Xt)/sd
            R={K:float((V[K]+(Ft[K]@(inv[K]@y)-yt)**2).mean()) for K in use}; cov=sorted(set(use)&cover[k]); 
            if not cov: continue
            star=cov[0]; best=min(R,key=R.get); low=nu(m,s)**k if r==0 else np.nan; und=[K for K in use if K not in cover[k]]
            res.append(dict(n=n,shift=nm,k=k,star=star,best=best,ok=best==star,low=low,under=min([R[K] for K in und],default=np.nan),match=R[star],guar=(R[star]<low) if und else True))
d=pd.DataFrame(res); print('smallest pointwise (variance big - variance small), should be >= 0 up to rounding:',lev)
i=d[d.low.notna()&d.under.notna()]; print('too-small models: shifted error below the bound nu^k in',int((i.under<i.low).sum()),'of',len(i),'cases')
print('guarantee applies (matched error < bound):',int(d[d.low.notna()].guar.sum()),'cases; best K is the matched one in',int(d[d.low.notna()&d.guar].ok.sum()))
print('all cases, share where matched K is best:'); print(d.pivot_table(index='shift',columns=['k','n'],values='ok').round(2).to_string())
print('nu per shift:',{a:round(nu(*b[:2]),3) for a,b in SH.items() if b[2]==0})
# 3. bound against the circuits trained earlier: target tanh(1.5x), mean shift 1; best possible shifted error of a model that cannot combine k inputs
h=lambda x:np.tanh(1.5*x); v=lambda x:w@h(x)**2-(w@h(x))**2; q=v(g+1)/v(g); print('variance ratio of tanh(1.5x) at mean shift 1:',round(q,3))
a=pd.concat([pd.read_csv(p) for p in glob.glob('../step2/a/*.csv')]); a['kind']=a.kind.astype(str)
for k,ks in ((2,['1','1L3']),(3,['1','1L3','2'])):
    s=a[(a.k==k)&a.kind.isin(ks)]; print(f'k={k}: bound {q**k:.3f}; trained too-small circuits: n={len(s)}, smallest shifted error {s["shift"].min():.3f}, below bound {int((s["shift"]<q**k).sum())}')
    m=a[(a.k==k)&(a.kind==str(k))]; print(f'     matched circuits: n={len(m)}, share with shifted error under the bound {(m["shift"]<q**k).mean():.2f}')
