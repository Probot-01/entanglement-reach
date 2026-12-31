"""Experiment 3: signal check and choice of K, training groups only (PLAN.md, "Picking K" and "Can the dataset answer the question?").
usage: pick3.py wheat|sap|maize|barley|simK (simK = simulated target of order K, a check of this code)"""
import sys,itertools,json,numpy as np,pandas as pd
from multiprocessing import Pool
H='/mnt/project-files/gate-pilot/'; LAM=(1.,10.,100.,1e3,1e4); REP=20; NTR=1600
def load(name):
    """X (rows, dates, inputs), y, group (kept whole when picking K), hold (kept whole in the signal check), draw (rows drawn evenly over these)"""
    if name=='wheat':
        d=pd.read_csv('/root/d/wheat3_train.csv'); V=['ndvi','fpar','temp','water','rain','rad']; return dict(X=np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in V],-1),y=d.y.values.astype(float),group=d.region.values,hold=d.cc.values,names=V)
    if name=='sap':
        d=pd.read_csv('/root/d/sap3_train.csv'); V=['ta','vpd','light','wind','rain30','daylen']; g=d.place.astype(str).values; return dict(X=np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in V],-1),y=d.y.values,group=g,hold=g,names=V)
    if name.startswith('maize'):
        sys.path[:0]=[H+'part1/final',H+'maize']; import run_final as F,run_m as R; s=name[6:]; o=[c for c in F.SOUND if c!=s]; f=pd.read_csv(H+'maize/plots.csv'); key=['loc','exp','range','row']; d=R.load(); y=d[key].merge(f[key].assign(y=F.stress(f,o)),on=key,validate='1:1').y.values; u=d['loc'].isin(o).values
        V=['ndvi_d','ndre_d','gndvi_d','nir_d','day']; X=np.stack([d[[f'{v}{t}' for t in range(1,7)]].values for v in V]+[np.repeat(d.poundsOfNitrogenPerAcre.values[:,None],6,1)],-1).astype(float); ok=u&np.isfinite(X).all((1,2)); return dict(X=X[ok],y=y[ok].astype(float),group=d.cell.values[ok],hold=d['loc'].values[ok],names=['ndvi','ndre','gndvi','nir','day','nitrogen'])
    if name.startswith('barley'):
        import pyreadr; d=list(pyreadr.read_r(H+'slot/barley_hordeum.rda').values())[0]; d=d[np.isfinite(d.timeAf.astype(float))]; w,v=name[7:].split('='); d=d[d[w]!=float(v)]; g=(d.temp.astype(str)+'_'+d.water.astype(str)).values; return dict(X=d[['temp','water','timeAf']].values.astype(float)[:,None],y=d.nCum.astype(float).values/d.nViable.astype(float).values,group=g,hold=g,names=['temp','water','time'])
    k=int(name[3:]); r=np.random.default_rng(5); n=6000; X=r.normal(size=(n,8,6)); a=2*np.arctan(X); T=[(i,) for i in range(6)] if k==1 else [(0,1),(4,5)] if k==2 else [(0,1,2),(3,4,5)]; f=sum(np.prod(np.sin(a[:,t][:,list(S)]),1) for t in range(8) for S in T); g=(np.arange(n)%30).astype(str); return dict(X=X,y=f/f.std()+.7*r.normal(size=n),group=g,hold=g,names=list('abcdef'))
def feats(X):     # cos and sin of each input's angle, and their products over up to 3 inputs of one date
    a=2*np.arctan(X); f=(np.cos(a),np.sin(a)); o=[];S=[];T=[]; q=X.shape[2]
    for m in (1,2,3):
        for t in itertools.combinations(range(q),m):
            for z in itertools.product((0,1),repeat=m): o.append(np.prod([f[z[i]][:,:,t[i]] for i in range(m)],0)); T+=[t]*X.shape[1]
        S.append(len(T))
    return np.concatenate(o,1).astype(np.float32),S,T
def path(A,y,B): # ridge predictions for B at every penalty; averages removed, not penalised
    m=A.mean(0); A=(A-m).astype(np.float64); B=(B-m).astype(np.float64); c=y.mean()
    if A.shape[1]<A.shape[0]: w,V=np.linalg.eigh(A.T@A); u=V.T@(A.T@(y-c)); P=B@V; return [P@(u/(np.maximum(w,0)+l))+c for l in LAM]
    w,V=np.linalg.eigh(A@A.T); u=V.T@(y-c); P=(B@A.T)@V; return [P@(u/(np.maximum(w,0)+l))+c for l in LAM]
def cv(F,y,g,nf,r):
    u=np.unique(g); nf=min(nf,len(u)); fo=pd.Series(r.permutation(len(u))%nf,u).loc[g].values; E=np.zeros((len(LAM),len(y)))
    for h in range(nf):
        a=fo!=h
        for i,p in enumerate(path(F[a],y[a],F[~a])): E[i,~a]=(p-y[~a])**2
    return pd.DataFrame(E.T).groupby(g).mean().values   # groups x penalties
def even(r,idx,g,n):   # n rows drawn evenly over groups; small groups give all they have
    L=sorted((r.permutation(idx[g[idx]==u]) for u in np.unique(g[idx])),key=len); o=[]; left=n
    for i,l in enumerate(L): k=min(len(l),int(np.ceil(left/(len(L)-i)))); o.append(l[:k]); left-=k
    return np.concatenate(o)
def repeat(D,name,s):
    """rows of one repeat: 20% of rows set aside for the shift check (same rows in every repeat), whole groups for validation, the rest to draw from"""
    n=len(D['y']); aside=np.random.default_rng(777).random(n)<.2; r=np.random.default_rng([20261225,s]); kind=name.split(':')[0]
    if kind=='maize': q=pd.factorize(D['group'])[0]; u=r.permutation(q.max()+1); va=np.isin(q,u[:len(u)//4])
    else: u=r.permutation(np.unique(D['hold'])); va=np.isin(D['hold'],u[:2 if kind=='wheat' else max(1,round(len(u)/5))])
    return even(r,np.where(~aside&~va)[0],D['hold'],NTR),np.where(~aside&va)[0],aside
def run(a):
    name,s=a; D=load(name); I,_,_=repeat(D,name,s); X=D['X'][I]; y=D['y'][I]; X=(X-X.mean((0,1)))/(X.std((0,1))+1e-9); g=D['group'][I]; h=D['hold'][I]; F,S,T=feats(X); r=lambda:np.random.default_rng([s,9]); B=[];lam=[]
    for j in range(3): E=cv(F[:,:S[j]],y,g,5,r()); i=int(E.mean(0).argmin()); B.append(E[:,i]); lam.append(i)
    i=int(np.argmin([b.mean() for b in B])); k=next(j+1 for j in range(3) if j==i or (B[j]-B[i]).mean()<=(B[j]-B[i]).std(ddof=1)/np.sqrt(len(B[i])))
    # signal check: whole countries/places held out, penalty chosen inside
    G=F[:,:S[k-1]]; u=np.unique(h); nf=min(5,len(u)); fo=pd.Series(r().permutation(len(u))%nf,u).loc[h].values; e=np.zeros(len(y)); c=np.zeros(len(y))
    for f in range(nf):
        t=fo!=f; i=int(cv(G[t],y[t],h[t] if len(np.unique(h[t]))>1 else g[t],5,r()).mean(0).argmin()); e[~t]=(path(G[t],y[t],G[~t])[i]-y[~t])**2; c[~t]=(y[t].mean()-y[~t])**2
    M=lambda v:pd.Series(v).groupby(h).mean().mean()
    G=(F[:,:S[1]]-F[:,:S[1]].mean(0)).astype(float); W=np.linalg.solve(G.T@G+LAM[lam[1]]*np.eye(S[1]),G.T@(y-y.mean())); q=X.shape[2]; Pm=np.zeros((q,q)); T=T[:S[1]]   # weight of each input pair, for the blocks
    for p in itertools.combinations(range(q),2): ix=[z for z,t in enumerate(T) if t==p]; Pm[p]=Pm[p[::-1]]=np.var(G[:,ix]@W[ix])/y.var()
    return dict(name=name,s=s,n=len(I),groups=len(B[0]),holds=len(u),pick=k,cv=[float(b.mean()/y.var()) for b in B],signal=float(1-M(e)/M(c)),P=Pm.tolist())
if __name__=='__main__':
    n=sys.argv[1]; J=[f'maize:{s}' for s in('Ames','Crawfordsville','MOValley')] if n=='maize' else [f'barley:temp={v}' for v in(8,12,16,20,24,28)]+[f'barley:water={v}' for v in(-1.5,-1.2,-.9,-.6,-.3,0.)] if n=='barley' else [n]
    with Pool(4) as p: R=p.map(run,[(j,s) for j in J for s in range(4 if n[:3]=='sim' else REP)],1)
    json.dump(R,open(f'pick_{n}.json','w')); d=pd.DataFrame(R)
    for j,z in d.groupby('name',sort=False): print(j,'rows',z.n.iloc[0],'groups',z.groups.min(),'-',z.groups.max(),'| picks',z.pick.value_counts().sort_index().to_dict(),'| CV error over variance, order 1/2/3',np.round(np.mean(z.cv.tolist(),0),3),'| signal: error cut vs constant %.1f%% (repeats %.1f to %.1f)'%(100*z.signal.mean(),100*z.signal.min(),100*z.signal.max()))
