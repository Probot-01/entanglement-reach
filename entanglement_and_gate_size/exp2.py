"""Experiment 2 training. usage: exp2.py OUTDIR jobs.json   job = [n,kind,trial,steps]   kinds as exp1, plus prod1/prod2/prod3"""
import sys,os,json,time,itertools,numpy as np,pandas as pd,torch; import exp1 as E
SEEDS=10; E.R=9*SEEDS; IN=["rain","temp","rad","awc","nit","sow"]
def load(p="/root/d/"):
    d=pd.read_csv(p+"samples.csv").merge(pd.read_csv(p+"sim.csv"),on="id"); d=d[(d.pp>=1000)&(d.days==120)&d.y.notna()].reset_index(drop=True); d["loss"]=(1-d.y/d.pp).clip(-1,1); d["climate"]=d.group//3; return d
def feats(X,j):
    a=2*np.arctan(X); f=[np.cos(a),np.sin(a)]; c=[np.ones(len(X))]; S=[1]; T_=[None]
    for m in range(1,j+1):
        for T in itertools.combinations(range(6),m):
            for z in itertools.product((0,1),repeat=m): c.append(np.prod([f[z[i]][:,T[i]] for i in range(m)],0)); T_.append(T)
        S.append(len(c))
    return np.stack(c,1),S,T_
LAM=(.01,.1,1,10,100)
def ridge(G,y,l): return np.linalg.solve(G.T@G+l*np.eye(G.shape[1]),G.T@y)
def rule(X,Y,reg):
    F,S,T=feats(X,3); u=np.unique(reg); fo=pd.Series(np.random.default_rng(0).permutation(len(u))%5,u).loc[reg].values; best=[]; lam=[]
    for j in (1,2,3):
        G=F[:,:S[j]]; r=[]
        for l in LAM:
            e=np.zeros(len(Y))
            for h in range(5): a=fo!=h; e[~a]=(G[~a]@ridge(G[a],Y[a],l)-Y[~a])**2
            r.append(e)
        i=int(np.argmin([e.mean() for e in r])); best.append(r[i]); lam.append(LAM[i])
    m=[e.mean() for e in best]; i=int(np.argmin(m)); k=next(j+1 for j in range(3) if m[j]<=m[i]+best[i].std()/np.sqrt(len(Y)))
    G=F[:,:S[2]]; w=ridge(G,Y,lam[1]); P=np.zeros((6,6))
    for p in itertools.combinations(range(6),2): c=[q for q,t in enumerate(T[:S[2]]) if t==p]; P[p]=P[p[::-1]]=np.var(G[:,c]@w[c])
    sc=lambda o:sum(P[o[a],o[b]] for a,b in ((0,1),(2,3),(4,5)))+sum(P[o[a],o[b]] for a,b in ((0,1),(0,2),(1,2),(3,4),(3,5),(4,5)))
    return k,max(itertools.permutations(range(6)),key=sc),m,P
def split(d,n,f,s):
    rng=np.random.default_rng([20261225,n,f,s]); tr=d[d.climate!=f]; reg=rng.permutation(sorted(tr.adm.unique())); c=int(.2*len(reg)); V=tr[tr.adm.isin(set(reg[:c]))]; T=tr[~tr.adm.isin(set(reg[:c]))]
    return T.iloc[rng.choice(len(T),n,replace=False)],V.iloc[rng.choice(len(V),n//4,replace=False)],d[d.climate==f]
def pack(d,n):
    O=[]
    for f in range(9):
        for s in range(SEEDS):
            T,V,Q=split(d,n,f,s); mu,sd=T[IN].mean().values,T[IN].std().values; a,b=T.loss.mean(),T.loss.std(); z=lambda q:((q[IN].values-mu)/sd,(q.loss.values-a)/b); X,Y=z(T); k,o,m,P=rule(X,Y,T.adm.values); o=list(o)
            O.append(dict(f=f,s=s,X=X[:,o],Y=Y,V=z(V)[0][:,o],U=z(V)[1],Q=z(Q)[0][:,o],QY=z(Q)[1],g=Q.group.values,k=k,o=o,cv=m,P=P))
    return O
def job(n,kind,trial,steps,out):
    t0=time.time(); D=pd.read_pickle(f"/root/d/pack{n}.pkl"); R=E.R; t=lambda q:torch.tensor(np.stack([x[q] for x in D]),dtype=torch.float32); X,Y,V,U=map(t,"XYVU"); torch.manual_seed(1000*trial+7)
    net=E.Net("prod",trial,int(kind[4])) if kind[:4]=="prod" else E.Net(kind,trial,1); lr=.01 if kind=="plain" else E.LR[trial]
    opt=torch.optim.Adam(net.parameters(),lr); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr/20); best=torch.full((R,),9e9); keep=[p.detach().clone() for p in net.parameters()]; at=torch.zeros(R)
    for it in range(1,steps+1):
        j=torch.randint(0,n,(200,)); opt.zero_grad(); ((net(X[:,j])-Y[:,j])**2).mean(1).sum().backward(); opt.step(); sch.step()
        if it%25==0:
            with torch.no_grad():
                v=((net(V)-U)**2).mean(1); b=v<best; best[b]=v[b]; at[b]=it
                for p,q in zip(net.parameters(),keep): q[b]=p[b]
    rows=[]
    with torch.no_grad():
        for p,q in zip(net.parameters(),keep): p.copy_(q)
        torch.save(dict(state=net.state_dict(),val=best),f'w2/{n}_{kind}_{trial}.pt')
        L=max(len(x["QY"]) for x in D); q=torch.zeros(R,L,6)
        for i,x in enumerate(D): q[i,:len(x["Q"])]=torch.tensor(x["Q"],dtype=torch.float32)
        z=torch.cat([net(c) for c in q.split(500,1)],1).numpy()
        for i,x in enumerate(D):
            e=(z[i,:len(x["QY"])]-x["QY"])**2
            for g in np.unique(x["g"]): rows.append(dict(n=n,kind=kind,trial=trial,f=x["f"],s=x["s"],g=g,mse=e[x["g"]==g].mean(),m=(x["g"]==g).sum(),val=float(best[i]),at=int(at[i]),k=x["k"]))
    pd.DataFrame(rows).to_csv(f"{out}/{n}_{kind}_{trial}.csv",index=False); return time.time()-t0
if __name__=="__main__":
    torch.set_num_threads(1); out,cfg=sys.argv[1:3]; os.makedirs(out,exist_ok=True); import multiprocessing as mp
    if cfg=="pack":
        d=load()
        for n in (400,1600): pd.to_pickle(pack(d,n),f"/root/d/pack{n}.pkl")
        sys.exit()
    def one(j):
        if os.path.exists(f"{out}/{j[0]}_{j[1]}_{j[2]}.csv"): return
        print(j,f"{job(*j,out):.0f}s",flush=True)
    with mp.get_context("fork").Pool(4,maxtasksperchild=1) as p: list(p.imap_unordered(one,json.load(open(cfg))))
