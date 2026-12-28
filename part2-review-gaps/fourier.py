"""Gap 3 (PLAN.md): block size named by our rule and by the Fourier test of arXiv 2611.05079, same training sets. usage: fourier.py"""
import sys,itertools,numpy as np,pandas as pd,exp1 as E,exp2 as X2
from multiprocessing import Pool
FR=np.array([-2,-1,1,2]); P2=list(itertools.combinations(range(6),2)); P3=list(itertools.combinations(range(6),3)); NP=300
def basis(X):
    n=len(X); u=(np.argsort(np.argsort(X,0,kind='stable'),0,kind='stable')+.5)/n*2*np.pi-np.pi; e=np.exp(-1j*u[:,:,None]*FR)   # n,6,4
    return [np.concatenate([np.einsum('na,nb->nab',e[:,i],e[:,j]).reshape(n,-1) for i,j in P2],1)/n, np.concatenate([np.einsum('na,nb,nc->nabc',e[:,i],e[:,j],e[:,k]).reshape(n,-1) for i,j,k in P3],1)/n]
def stat(C,m,kind):   # C: draws x coefficients
    if kind=='power': return (abs(C)**2).sum(1)
    if m==2: s=np.linalg.svd(C.reshape(len(C),15,4,4),compute_uv=False)**2; return s[...,1:].sum((1,2))
    T=C.reshape(len(C),20,4,4,4); o=[np.linalg.svd(np.moveaxis(T,a,2).reshape(len(C),20,4,16),compute_uv=False)**2 for a in(2,3,4)]; return np.max([s[...,1:].sum(-1) for s in o],0).sum(1)
def resid(X,Y,grp):   # what our ridge leaves after orders up to 1, up to 2
    F,S,_=X2.feats(X,2); u=np.unique(grp); fo=pd.Series(np.random.default_rng(0).permutation(len(u))%5,u).loc[grp].values; o=[]
    for j in(1,2):
        G=F[:,:S[j]]; r=[sum(((G[fo==h]@X2.ridge(G[fo!=h],Y[fo!=h],l)-Y[fo==h])**2).sum() for h in range(5)) for l in X2.LAM]; o.append(Y-G@X2.ridge(G,Y,X2.LAM[int(np.argmin(r))]))
    return o
def tests(X,Y,grp,seed):
    r=np.random.default_rng([20261228,*seed]); B=basis(X); Pm=np.stack([np.arange(len(Y))]+[r.permutation(len(Y)) for _ in range(NP)]); R=resid(X,Y,grp); o={}
    for name,kind,ys in(('F1','rank',(Y-Y.mean(),)*2),('F2','power',(Y-Y.mean(),)*2),('F3','power',R)):
        k=1
        for m in(2,3):
            y=ys[m-2]-ys[m-2].mean(); s=stat(y[Pm]@B[m-2],m,kind); sig=s[0]>np.quantile(s[1:],.975); o[f'{name}_p{m}']=(1+(s[1:]>=s[0]).sum())/(NP+1); k=m if sig else k
        o[name]=k
    return o
def rule1(X,Y):       # experiment 1's rule, same folds (row number modulo 5)
    F,S,_=X2.feats(X,3); n=len(Y); fo=np.arange(n)%5; best=[]
    for j in(1,2,3):
        G=F[:,:S[j]]; r=[]
        for lam in X2.LAM:
            e=np.zeros(n)
            for h in range(5): e[fo==h]=(G[fo==h]@X2.ridge(G[fo!=h],Y[fo!=h],lam)-Y[fo==h])**2
            r.append(e)
        best.append(min(r,key=lambda e:e.mean()))
    m=[e.mean() for e in best]; i=int(np.argmin(m)); return next(j+1 for j in range(3) if m[j]<=m[i]+best[i].std()/np.sqrt(n))
def one(j):
    if j[0]=='sim': _,f,k,n,r=j; D=E.data(f,k,n,r,20261224); X,Y=D['X'],D['Y']; return dict(set='sim',fam=f,k=k,n=n,rep=r,rule=rule1(X,Y),**tests(X,Y,np.arange(n)//5 if 0 else np.arange(n),(1,k,n,r)))
    _,n,i=j; d=PK[n][i]; return dict(set='crop',n=n,f=d['f'],s=d['s'],rule=d['k'],**tests(d['X'],d['Y'],np.arange(len(d['Y'])),(2,n,i)))
if __name__=='__main__':
    PK={n:pd.read_pickle(f'/root/d/pack{n}.pkl') for n in(400,1600)}
    if sys.argv[1:]==['time']:
        import time
        for j in(('sim','copy',2,400,0),('sim','copy',1,1600,0),('sim','rough',3,1600,0),('crop',400,0),('crop',1600,0)): t=time.time(); print(j,one(j),round(time.time()-t,1),'s')
        sys.exit()
    J=[('sim',f,k,n,r) for f in('copy','rough') for k in(1,2,3) for n in(400,1600) for r in range(30)]+[('crop',n,i) for n in(400,1600) for i in range(90)]
    with Pool(4) as p: pd.DataFrame(p.map(one,J,4)).to_csv('fourier_picks.csv',index=False)
