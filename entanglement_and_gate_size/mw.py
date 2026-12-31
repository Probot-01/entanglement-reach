"""Gap 1 (PLAN.md): Meyer-Wallach Q1 and Scott's Q2, Q3 of the six-qubit state just before measurement. usage: mw.py check|random|exp3|exp12"""
import sys,os,glob,json,itertools,numpy as np,pandas as pd,torch,exp1 as E
from multiprocessing import Pool
torch.set_num_threads(1); os.environ['OPEN_UNSEEN']='yes'
def purities(r,i,K):   # r,i: R,blocks,B,2^K -> {subset of the block: purity (R,blocks,B)}
    psi=torch.complex(r.double(),i.double()); o={():torch.ones(psi.shape[:-1],dtype=torch.float64)}; sh=psi.shape[:-1]; T=psi.reshape(*sh,*[2]*K); h=len(sh)
    for m in(1,2,3):
        for S in itertools.combinations(range(K),m):
            rest=[q for q in range(K) if q not in S]; A=T.permute(*range(h),*[h+q for q in S],*[h+q for q in rest]).reshape(*sh,2**m,-1); rho=A@A.conj().transpose(-1,-2); o[S]=(rho.abs()**2).sum((-1,-2))
    return o
def Q(net,u):          # Q1, Q2, Q3 per repeat and row; blocks are independent, so purities multiply
    K=net.K; r,i=net.slow(u,state=True); p=purities(r,i,K); out=[]
    for m in(1,2,3):
        t=[]
        for S in itertools.combinations(range(6),m):
            v=1.
            for b in range(6//K): v=v*p[tuple(q-b*K for q in S if q//K==b)][:,b]
            t.append(v)
        out.append(2**m/(2**m-1)*(1-torch.stack(t).mean(0)))
    return torch.stack(out,-1)      # R,B,3
def enc(net,a): return a[:,:,None]*net.w[:,None]
def random(seed):
    rows=[]; E.R=2000; g=torch.Generator().manual_seed(seed); torch.manual_seed(seed); a=E.at(torch.randn(2000,50,6,generator=g))
    for k in('1','2','3','6'):
        for how in('random angles','start of training'):
            n=E.Net(k,0,1)
            if how[0]=='r': n.ph.data=torch.rand_like(n.ph)*2*np.pi; n.th.data=torch.rand_like(n.th)*2*np.pi
            with torch.no_grad(): q=Q(n,enc(n,a)).mean(1).numpy()
            rows.append((how,k,*q.mean(0),q[:,0].std()))
    return pd.DataFrame(rows,columns='circuit K Q1 Q2 Q3 sdQ1'.split())
def exp3(j):
    import pick3 as P,train3 as T,score3 as S; S.OPEN=True; E.R=T.R; name,n,net,kind=j; L=[torch.load(f"/root/w3/runs/{T.fname([name,n,net,kind,t])}",weights_only=False) for t in(0,1,2)]; b=np.argmin([d['val'] for d in L],0)
    Z=P.load(name); o=T.order(name,Z['names']); X,y,g,sub=S.unseen(name); i=np.random.default_rng(1).permutation(len(X))[:500]; x=torch.tensor(np.stack([np.clip((X[i][:,:,o]-L[b[r]]['mu'][r])/L[b[r]]['sd'][r],-8,8) for r in range(T.R)]),dtype=torch.float32); D=x.shape[2]; x=x.reshape(T.R,-1,6)
    m=E.Net(kind,0,1)
    with torch.no_grad():
        for k in('w','ph','th'): getattr(m,k).copy_(torch.stack([L[b[r]]['state']['g.'+k][r] for r in range(T.R)]))
        q=torch.cat([Q(m,enc(m,E.at(c))) for c in x.split(1000,1)],1).mean(1).numpy()
    return [(name,n,net,kind,r,*q[r]) for r in range(T.R)]
def exp12(j):
    w,n,kind=j[0],j[-2],j[-1]; f=(lambda t:f"w1/{j[1]}_{j[2]}_{n}_{kind}_{t}.pt") if w=='sim' else (lambda t:f"w2/{n}_{kind}_{t}.pt"); L=[torch.load(f(t)) for t in(0,1,2)]; v=torch.stack([d['val'] for d in L]); b=v.argmin(0); R=len(b); E.R=R
    if w=='sim': x=torch.randn(R,500,6,generator=torch.Generator().manual_seed(5))
    else: D=pd.read_pickle(f'/root/d/pack{n}.pkl'); rg=np.random.default_rng(1); x=torch.tensor(np.stack([d['Q'][rg.integers(0,len(d['Q']),500)] for d in D]),dtype=torch.float32)
    m=E.Net(kind,0,1)
    with torch.no_grad():
        for k in('w','ph','th'): getattr(m,k).copy_(torch.stack([L[b[r]]['state'][k][r] for r in range(R)]))
        q=Q(m,enc(m,E.at(x))).mean(1).numpy()
    return [('_'.join(map(str,j[:-2])),n,'linear',kind,r,*q[r]) for r in range(R)]
if __name__=='__main__':
    a=sys.argv[1]; C='data n net K rep Q1 Q2 Q3'.split()
    if a=='check':    # known states, then a full 64-amplitude state built separately
        g=lambda v:torch.tensor(v,dtype=torch.float64)[None,None,None]; ghz=np.zeros(64); ghz[[0,63]]=2**-.5; w=np.zeros(64); w[[1,2,4,8,16,32]]=6**-.5
        class N:  pass
        for nm,s,want in(('six-qubit GHZ',ghz,(1,2/3,4/7)),('six-qubit W',w,(2*(1-(1+25)/36),None,None))): n=N(); n.K=6; n.slow=lambda u,state:(g(s),g(s*0)); print(nm,Q(n,None)[0,0].numpy().round(4),'expected',want)
        n=N(); n.K=2; bell=np.array([1,0,0,1])/2**.5; n.slow=lambda u,state:(torch.tensor(np.stack([bell]*3))[None,:,None],torch.zeros(1,3,1,4,dtype=torch.float64)); q=Q(n,None)[0,0].numpy(); print('three Bell pairs',q.round(4),'expected Q1 1, Q2',round(4/3*(1-(3*1+12*.25)/15),4))
        E.R=2; torch.manual_seed(0); n=E.Net('3',0,1); n.th.data=torch.randn_like(n.th)*2; n.ph.data=torch.randn_like(n.ph)*2; u=enc(n,E.at(torch.randn(2,4,6))); q=Q(n,u); r,i=n.slow(u,state=True); psi=torch.complex(r,i).detach().numpy(); worst=0
        for R in range(2):
            for B in range(4):
                full=np.kron(psi[R,0,B],psi[R,1,B]).reshape([2]*6)
                for m in(1,2,3):
                    pu=[]
                    for S in itertools.combinations(range(6),m): A=np.moveaxis(full,S,range(m)).reshape(2**m,-1); pu.append(np.trace((A@A.conj().T)@(A@A.conj().T)).real)
                    worst=max(worst,abs(2**m/(2**m-1)*(1-np.mean(pu))-q[R,B,m-1].item()))
        print('two blocks of 3 against the full state: largest difference %.1e'%worst)
    elif a=='random':
        d=random(1); print(d.round(3).to_string(index=False)); d.to_csv('mw_random.csv',index=False)
    else:
        if a=='exp3': J=[(q,n,net,k) for q in['wheat','sap']+['barley:'+v for v in json.load(open('PICKS.json'))['barley']]+['maize:'+s for s in('Ames','Crawfordsville','MOValley')] for n in((1600,) if q[:5]=='maize' else (400,1600)) for net in('tcn','linear') for k in('2','3','6')]; f=exp3
        else: J=[('sim',m,k,n,K) for m in('copy','rough') for k in(1,2,3) for n in(400,1600) for K in('2','3','6')]+[('crop',n,K) for n in(400,1600) for K in('2','3','6')]; f=exp12
        with Pool(4) as p: d=pd.DataFrame(sum(p.map(f,J,1),[]),columns=C)
        d.to_csv(f'mw_{a}.csv',index=False); d['set']=d.data.str.split(':').str[0]; print(d.groupby(['set','n','net','K'])[['Q1','Q2','Q3']].mean().round(3).to_string())
