"""Random folds and entangling range: exact identity for cross-validation, monotone gap in sample, and simulation.
y = f(x) + u_site + e. Ridge of order r uses products of cos/sin features of up to r inputs (nested)."""
import numpy as np,itertools,sys,json
from multiprocessing import Pool
def feats(X):
    a=2*np.arctan(X); f=(np.cos(a),np.sin(a)); o=[];S=[]
    for m in(1,2,3):
        for t in itertools.combinations(range(X.shape[1]),m):
            for z in itertools.product((0,1),repeat=m): o.append(np.prod([f[z[i]][:,t[i]] for i in range(m)],0))
        S.append(len(o))
    F=np.stack(o,1); return F,S
def smoother(A,B,lam):   # weights W with prediction W y ; columns centred on training rows, intercept unpenalised
    m=A.mean(0); A=A-m; B=B-m; n=len(A); C=np.eye(n)-1/n; G=A@A.T+lam*np.eye(n); return B@A.T@np.linalg.solve(G,C)+1/n
def cvW(F,fold,lam):
    n=len(F); W=np.zeros((n,n))
    for h in np.unique(fold): t=fold!=h; W[np.ix_(~t,t)]=smoother(F[t],F[~t],lam)
    return W
def one(a):
    s,share,site_x=a; r=np.random.default_rng([31,s,int(100*share),int(100*site_x)]); G,m=30,14; n=G*m; site=np.repeat(np.arange(G),m); b=np.eye(G)[site]
    X=np.sqrt(site_x)*r.normal(size=(G,6))[site]+np.sqrt(1-site_x)*r.normal(size=(n,6)); a_=2*np.arctan(X); f=(np.sin(a_)*r.choice([-1,1],6)).sum(1); f/=f.std()
    u=np.sqrt(share)*r.normal(size=G)[site]; y=f+u+.5*r.normal(size=n); F,S=feats(X); rf=r.permutation(n)%5; gf=(r.permutation(G)%5)[site]; o={}
    LAM=(.1,1.,10.,100.); E={'random':[],'group':[]}; gap=[];ins=[]
    for q in range(3):
        A=F[:,:S[q]]; best={}
        for how,fo in(('random',rf),('group',gf)):
            e=[]
            for l in LAM: W=cvW(A,fo,l); e.append((((W@y-y)**2),W))
            i=int(np.argmin([z[0].mean() for z in e])); E[how].append(e[i][0]); best[how]=(LAM[i],e[i][1])
        W=cvW(A,rf,10.); gap.append(2*share*np.trace(W@(b@b.T))/n); H=smoother(A,A,10.); ins.append(2*share*np.trace(H@(b@b.T))/n)
    for how in E:
        B=[pd_mean(e,(site if how=='group' else np.arange(n)%30)) for e in E[how]]; i=int(np.argmin([z.mean() for z in B])); k=next(j+1 for j in range(3) if j==i or (B[j]-B[i]).mean()<=(B[j]-B[i]).std(ddof=1)/np.sqrt(len(B[i]))); o[how]=k; o[how+'_min']=i+1
    return dict(share=share,site_x=site_x,gap=gap,ins=ins,**o)
def pd_mean(e,g): return np.bincount(g,e)/np.bincount(g)
def identity(a):
    """exact expectation check: fixed X, W; draws of u,e; new-site error minus random-CV error = 2 su2 tr(W ZZ')/n"""
    s,=a; r=np.random.default_rng([77,s]); G,m=20,8; n=G*m; site=np.repeat(np.arange(G),m); Z=np.eye(G)[site]; X=.7*r.normal(size=(G,6))[site]+.7*r.normal(size=(n,6)); F,S=feats(X); rf=r.permutation(n)%5; f=np.sin(2*np.arctan(X)).sum(1); su2=.6; q=s%3; W=cvW(F[:,:S[q]],rf,1.); N=20000; u=np.sqrt(su2)*r.normal(size=(N,G)); un=np.sqrt(su2)*r.normal(size=(N,n)); e=.5*r.normal(size=(N,n)); y=f+u[:,site]+e; p=y@W.T; known=((p-y)**2).mean(); new=((p-(f+un+e))**2).mean(); return q+1,new-known,2*su2*np.trace(W@Z@Z.T)/n
def mono(a):
    """smallest eigenvalue of H_{r+1}-H_r at a common penalty; and whether the CV gap is monotone"""
    s,=a; r=np.random.default_rng([78,s]); n=90; X=r.normal(size=(n,6)); F,S=feats(X); l=10.**r.integers(-2,4); H=[smoother(F[:,:k],F[:,:k],l) for k in S]; return min(np.linalg.eigvalsh((H[i+1]-H[i]+(H[i+1]-H[i]).T)/2).min() for i in(0,1))
if __name__=='__main__':
    import os; from collections import defaultdict
    with Pool(4) as p:
        print('identity (order, simulated gap, formula):'); [print('  ',q,'%.4f %.4f'%(a,b)) for q,a,b in p.map(identity,[(s,) for s in range(6)])]
        print('smallest eigenvalue of H_{r+1}-H_r over 300 draws: %.1e'%min(p.map(mono,[(s,) for s in range(300)])))
        R=int(sys.argv[1]); J=[(s,v,c) for c in(.3,.6,.9) for v in(0,.15,.3,.6) for s in range(R)]; D=defaultdict(list)
        for x in p.imap_unordered(one,J,4): D[x['site_x'],x['share']].append(x)
    for k in sorted(D):
        d=D[k]; f=lambda c:100*np.mean([x[c]>1 for x in d]); g=np.array([x['gap'] for x in d]); print('inputs shared by site %.1f, site effect %.2f:'%k,'too large, random %.0f%% (min rule %.0f%%), grouped %.0f%% (%.0f%%)'%(f('random'),f('random_min'),f('group'),f('group_min')),'| CV gap at penalty 10:',g.mean(0).round(3),'monotone in',f"{100*np.mean((np.diff(g)>=0).all(1)):.0f}%",'| in sample',np.mean([x['ins'] for x in d],0).round(3),flush=True)
    json.dump({str(k):D[k] for k in D},open('/root/w/theorem.json','w'))
