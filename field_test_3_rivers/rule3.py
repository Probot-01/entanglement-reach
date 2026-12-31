"""Readout-aware rule. For each repeat: train the unentangled gate (K=1) with its readout on four fifths of the groups, predict the fifth left out (five turns, validation groups apart),
then fit products of two or three inputs by ridge regression to the errors left on those four fifths, and ask whether they lower the error on the fifth left out (nothing from that fifth is used).
usage: rule2.py DATASET NET N OUT.json"""
import os,sys,json,math; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,torch,loader,pick3 as P,train3 as T
from multiprocessing import Pool
def rows(name,n):
    D=P.load(name); o=T.order(name,D['names']); P.NTR=n; return D,D['X'][:,:,o],[P.repeat(D,name,s) for s in range(T.R)]
def folds(D,I,s):   # same fold rule as the ridge rule: whole groups
    g=D['group'][I]; u=np.unique(g); nf=min(5,len(u)); import pandas as pd; return pd.Series(np.random.default_rng([s,9]).permutation(len(u))%nf,u).loc[g].values
def fit(a):
    """one outer fold, one learning rate, 20 repeats side by side -> validation error and predictions for the fold left out"""
    name,n,net,h,trial=a; torch.set_num_threads(1); D,X,rp=rows(name,n); vn=min(max(n//4,100),min(len(t[1]) for t in rp)); d=[]
    for s,(I,Va,_) in enumerate(rp):
        f=folds(D,I,s); tr=I[f!=h]; te=I[f==h]; g=np.random.default_rng([4,s]); Va=g.permutation(P.even(g,Va,D['hold'],vn))[:vn]; mu,sd=X[tr].mean((0,1)),X[tr].std((0,1))+1e-9; a_,b=D['y'][tr].mean(),D['y'][tr].std(); z=lambda i:np.clip((X[i]-mu)/sd,-8,8); d.append((z(tr),(D['y'][tr]-a_)/b,z(Va),(D['y'][Va]-a_)/b,z(I),I,a_,b))
    m=min(len(q[1]) for q in d); r=np.random.default_rng(h); ten=lambda v:torch.tensor(np.stack(v),dtype=torch.float32); J=[r.permutation(len(q[1]))[:m] for q in d]
    A,B,V,U=ten([q[0][j] for q,j in zip(d,J)]),ten([q[1][j] for q,j in zip(d,J)]),ten([q[2] for q in d]),ten([q[3] for q in d]); torch.manual_seed(1000*trial+7+h); f=T.Net(net,'1',trial,X.shape[1],1); lr=T.E.LR[trial]; G=torch.Generator().manual_seed(trial); steps=2000
    opt=torch.optim.Adam([p for p in f.parameters() if p is not None],lr); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr/20); best=torch.full((T.R,),9e9); S=f.state_dict(); keep={k:v.clone() for k,v in S.items()}; dim=lambda k:1 if k in('t.g','t.d','t.m','t.v') else 0
    for it in range(1,steps+1):
        j=torch.randint(0,m,(64,),generator=G); opt.zero_grad(); ((f(A[:,j])-B[:,j])**2).mean(1).sum().backward(); opt.step(); sch.step()
        if it%25==0:
            f.eval()
            with torch.no_grad():
                v=((f(V)-U)**2).mean(1); b=v<best; best[b]=v[b]
                for k,q in f.state_dict().items(): keep[k].__setitem__((slice(None),b),q[:,b]) if dim(k) else keep[k].__setitem__(b,q[b])
            f.train()
    f.load_state_dict(keep); f.eval(); L=max(len(q[5]) for q in d); Z=ten([np.concatenate([q[4],np.repeat(q[4][:1],L-len(q[4]),0)]) for q in d])
    with torch.no_grad(): p=torch.cat([f(c) for c in Z.split(500,1)],1).numpy()
    return h,trial,best.numpy(),[(q[5],p[s,:len(q[5])]*q[7]+q[6]) for s,q in enumerate(d)]
def decide(y,g,fo,Pm,Xz):
    """Pm[h]: predictions for every row by the model trained without fold h"""
    import pandas as pd
    F,S,_=P.feats(Xz); G=pd.Series(g); gm=lambda q:pd.DataFrame(q).groupby(g).mean().values; b0=np.zeros(len(y)); E=[np.zeros((len(y),len(P.LAM))) for _ in S]
    for h in range(len(Pm)):
        t=fo!=h; e=y-Pm[h]; b0[~t]=e[~t]**2
        for j,q in enumerate(S):
            for i,p in enumerate(P.path(F[t][:,:q],e[t],F[~t][:,:q])): E[j][~t,i]=(e[~t]-p)**2
    B=[]; base=gm(b0)[:,0]
    for M in E: M=gm(M); B.append(M[:,int(M.mean(0).argmin())])
    if base.mean()<=B[0].mean(): B[0]=base        # no correction counts as order 1
    i=int(np.argmin([b.mean() for b in B])); k=next(j+1 for j in range(3) if j==i or (B[j]-B[i]).mean()<=(B[j]-B[i]).std(ddof=1)/np.sqrt(len(B[i])))
    return k,[float(base.mean())]+[float(b.mean()) for b in B]
def fin(a):
    name,n,s,I,Pm=a; D,X,rp=rows(name,n); x=D['X'][I]; x=(x-x.mean((0,1)))/(x.std((0,1))+1e-9); y=D['y'][I]; k,c=decide(y,D['group'][I],folds(D,I,s),Pm,x); v=y.var(); return dict(name=name,s=s,pick=k,cv=[float(q/v) for q in c],vary=float(v))
if __name__=='__main__':
    name,net,n,out=sys.argv[1:5]; n=int(n); D,X,rp=rows(name,n); nf=min(5,min(len(np.unique(D['group'][t[0]])) for t in rp))
    with Pool(int(os.environ.get('W','4'))) as p:
        R=p.map(fit,[(name,n,net,h,t) for h in range(nf) for t in range(3)],1); J=[]
        for s in range(T.R): J.append((name,n,s,rp[s][0],[min((x for x in R if x[0]==h),key=lambda x:x[2][s])[3][s][1] for h in range(nf)]))
        np.save(out.replace('.json','.npy'),np.array(J,dtype=object),allow_pickle=True); O=p.map(fin,J,1)
    json.dump(O,open(out,'w')); print(name,net,n,'votes',[sum(o['pick']==k for o in O) for k in(1,2,3)],'left / after order 1,2,3 (share of variance)',np.round(np.mean([o['cv'] for o in O],0),4),flush=True)
