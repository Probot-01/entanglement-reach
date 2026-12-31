"""Experiment 1 for 6, 8 or 12 qubits, open chains (6c) and the second circuit design (6z). SIM_N, SIM_R, SIM_BATCH in the environment. usage: exp1.py OUTDIR CONFIG.json   (list of [family,k,n,kind,trial,steps,seedbase])   see PLAN.md
One job trains R=30 repeats side by side (independent parameters, data and noise) for one gate and one tuning trial."""
import sys, os, json, time, numpy as np, pandas as pd, torch
from qgate2 import Gate,spec
SLOW=False
N, R, BATCH, TEST = (int(os.environ.get(a,b)) for a,b in(('SIM_N',6),('SIM_R',30),('SIM_BATCH',200),('SIM_TEST',4000)))
LR = (.01, .03, .1); WIDTH = (8, 32, 128)          # 3 tuning trials: learning rates, or widths for the plain network
LEVELS = [("none",0.)]+[("mean",v) for v in (.5,1.,1.5,2.,3.)]+[("spread",v) for v in (.25,.5,1.5,2.,3.)]+[("corr",v) for v in (.3,.6,.9)]
at = lambda x: 2*torch.atan(x)
# ---------- targets: each one-input function is centred with variance 1 under N(0,1) ----------
GX = np.polynomial.hermite_e.hermegauss(200); GX = (GX[0], GX[1]/GX[1].sum())
def raw(x, typ, c):
    return np.where(typ==0, 2*x/(1+x*x), np.where(typ==1, np.maximum(x-c,0), np.where(typ==2, np.abs(x-c), np.where(typ==3, np.tanh(4*(x-c)), np.tanh(1.5*x)))))
_f = np.linspace(-10,10,40001); _p = np.exp(-_f**2/2); _p /= _p.sum()   # fine grid: kinks need more than Gauss nodes
def h(x, typ, c):
    v = raw(_f[:,None], typ, c); m = _p@v; s = np.sqrt(_p@(v-m)**2); return (raw(x,typ,c)-m)/s
def terms(k): return [(i,) for i in range(N)] if k==1 else {6:[(0,1),(4,5)],8:[(0,1),(4,5)],12:[(0,1),(6,7)]}[N] if k==2 else {6:[(0,1,2),(3,4,5)],12:[(0,1,2),(6,7,8)]}[N]
def truth(x, k, typ, c, w):
    H = h(x,typ,c); return sum(w[j]*np.prod(H[:,list(T)],1) for j,T in enumerate(terms(k)))
def data(fam, k, n, r, base):
    rng = np.random.default_rng([base, {"copy":0,"rough":1,"tanh":2,"noisy":3}[fam], k, n, r]+([] if N==6 else [N]))
    typ = np.zeros(N,int) if fam in("copy","noisy") else np.full(N,4) if fam=="tanh" else rng.integers(1,5,N); c = rng.uniform(-.5,.5,N)
    w = rng.choice([-1,1],len(terms(k)))*rng.uniform(.5,1.5,len(terms(k))); w = w/np.sqrt((w**2).sum())   # target variance exactly 1
    F = lambda x: truth(x,k,typ,c,w); sd = 2. if fam=="noisy" else .5
    X, V = rng.normal(size=(n,N)), rng.normal(size=(n//4,N)); Y, U = F(X)+sd*rng.normal(size=n), F(V)+sd*rng.normal(size=n//4)
    z, z0, sg = rng.normal(size=(TEST,N)), rng.normal(size=(TEST,1)), rng.choice([-1.,1.],N); T = []
    for a,v in LEVELS: T.append(z if a=="none" else z+v*sg if a=="mean" else z*v if a=="spread" else np.sqrt(1-v)*z+np.sqrt(v)*z0*sg)
    return dict(X=X,Y=Y,V=V,U=U,T=T,FT=[F(t) for t in T],typ=typ,c=c,w=w,sg=sg)
# ---------- gates ----------
def cnot_perm(K):
    d=2**K; i=torch.arange(d); bit=lambda q:(i>>(K-1-q))&1; Z=torch.stack([1.-2*bit(q) for q in range(K)]); p=i.clone()
    for j in range(K if K>2 else K-1): m=i^(bit(j)<<(K-1-(j+1)%K)); p=p[m]
    return Z,p
def kron(M):   # M (...,K,2,2) -> (...,2^K,2^K)
    o=M[...,0,:,:]
    for q in range(1,M.shape[-3]): o=torch.einsum("...ab,...cd->...acbd",o,M[...,q,:,:]).flatten(-4,-3).flatten(-2,-1)
    return o
def rot(t): c,s=torch.cos(t/2),torch.sin(t/2); return torch.stack([torch.stack([c,-s],-1),torch.stack([s,c],-1)],-2)
class Net(torch.nn.Module):
    def __init__(s, kind, trial, k):
        super().__init__(); P=lambda *z,e=.1:torch.nn.Parameter(e*torch.randn(R,*z)); s.kind=kind; Q=torch.nn.Parameter
        s.c=Q(torch.zeros(R,1,1)); s.h=P(N,1)
        if kind=="plain": W=WIDTH[trial]; s.w1,s.b1=Q(torch.randn(R,N,W)/N**.5),P(1,W,e=.5); s.w2,s.b3=Q(torch.randn(R,W,W)/W**.5),P(1,W,e=.5); s.h=P(W,1); return
        if kind=="none": return
        s.b2=P(2,N)
        if kind=="tanh": s.w,s.b,s.v=P(N,5,e=.7),P(1,5,e=.5),P(5,2*N); return
        s.v=P(2,N)
        if kind=="prod":   # products of up to k inputs inside the block
            s.K=k; m=N//k; S=[(q,T) for q in range(k) for b in range(2**k) if (T:=[i for i in range(k) if b>>i&1]) and q in T]
            s.q=torch.tensor([q for q,_ in S]); s.mask=torch.tensor([[i in T for i in range(k)] for _,T in S]); s.wi,s.bi=Q(1+.1*torch.randn(R,m,k,k)),P(m,k,k); s.co=P(m,len(S),e=.5); return
        s.L=3 if kind=="1L3" else 2; s.K,s.mode=(1,0) if kind in("mix","1L3","1b") else spec(kind)
        s.w=Q(torch.ones(R,s.L,N) if kind!="mix" else torch.eye(N).expand(R,s.L,N,N)+.1*torch.randn(R,s.L,N,N)); s.ph,s.th=P(s.L,N),P(s.L,N)
        if kind=='1b': s.o=P(1,N)          # trainable offset of the first encoding angle: the direction K=1 lacks
    def z(s,x):
        B=x.shape[1]; K=s.K; m=N//K
        if s.kind=="prod":
            u=torch.tanh(x.view(R,B,m,1,K)*s.wi[:,None]+s.bi[:,None]); g=torch.where(s.mask,u[...,s.q,:],torch.ones(())).prod(-1)*s.co[:,None]
            return torch.zeros(R,B,m,K).index_add(3,s.q,g).reshape(R,B,N)
        a=at(x); u=torch.stack([a@s.w[:,l] for l in range(s.L)],2) if s.kind=="mix" else a[:,:,None]*s.w[:,None]
        if s.kind=="1b": u=u+torch.stack([s.o.expand(-1,B,-1),torch.zeros_like(a)],2)
        if SLOW: return s.slow(u)
        return Gate.apply(u,s.ph,s.th,s.K,s.mode)
    def slow(s,U0,state=False):   # the old code of experiment 1, kept as the check and for the state itself
        B=U0.shape[1]; K=s.K; m=N//K; r=i=None
        for l in range(s.L):
            u=U0[:,:,l].reshape(R,B,m,K).transpose(1,2); co,si=torch.cos(u/2),torch.sin(u/2)
            if r is None:
                r=torch.ones(R,m,B,1)
                for q in range(K): r=(r[...,None]*torch.stack([co[...,q],si[...,q]],-1)[...,None,:]).flatten(-2)
                i=torch.zeros_like(r)
            else:
                y=torch.stack([r,i])
                for q in range(K):
                    y=y.view(2,R,m,B,2**q,2,-1); A,C=y[...,0,:],y[...,1,:]; f,n=co[...,q][...,None,None],si[...,q][...,None,None]; y=torch.stack([f*A-n*C,n*A+f*C],-2)
                r,i=y.reshape(2,R,m,B,2**K)
            g=-.5*(s.ph[:,l].view(R,m,K)@s.Z); U=kron(rot(s.th[:,l].view(R,m,K)))[...,s.p,:].transpose(-1,-2)  # RY then CNOT ring, as a right-multiplied matrix
            Ur,Ui=g.cos()[...,None]*U,g.sin()[...,None]*U; r,i=r@Ur-i@Ui,r@Ui+i@Ur
        if state: return r,i      # R, blocks, B, 2^K
        return ((r*r+i*i)@s.Z.T).transpose(1,2).reshape(R,B,N)
    def forward(s,x):
        if s.kind=="plain": return (torch.tanh(torch.tanh(x@s.w1+s.b1)@s.w2+s.b3)@s.h+s.c)[...,0]
        if s.kind=="none": return (x@s.h+s.c)[...,0]
        if s.kind=="tanh": o=torch.tanh(torch.tanh(x@s.w+s.b)@s.v+s.b2.view(R,1,2*N)); A,T=o[...,:N],o[...,N:]
        else: z=s.z(x); A,T=torch.tanh(z*s.v[:,None,0]+s.b2[:,None,0]),torch.tanh(z*s.v[:,None,1]+s.b2[:,None,1])
        return (((1+A)*x+T)@s.h+s.c)[...,0]
def job(fam,k,n,kind,trial,steps,base):
    t0=time.time(); D=[data(fam,k,n,r,base) for r in range(R)]; t=lambda q:torch.tensor(np.stack([d[q] for d in D]),dtype=torch.float32)
    X,Y,V,U=map(t,"XYVU"); torch.manual_seed(1000*trial+7); net=Net(kind,trial,k); lr=.01 if kind=="plain" else LR[trial]
    opt=torch.optim.Adam(net.parameters(),lr); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr/20)
    best=torch.full((R,),9e9); keep=[p.detach().clone() for p in net.parameters()]; at_=torch.zeros(R)
    for it in range(1,steps+1):
        j=torch.randint(0,n,(BATCH,)); opt.zero_grad(); ((net(X[:,j])-Y[:,j])**2).mean(1).sum().backward(); opt.step(); sch.step()
        if it%25==0:
            with torch.no_grad():
                v=((net(V)-U)**2).mean(1); b=v<best; best[b]=v[b]; at_[b]=it
                for p,q in zip(net.parameters(),keep): q[b]=p[b]
    rows=[]
    with torch.no_grad():
        for p,q in zip(net.parameters(),keep): p.copy_(q)
        tr=((net(X)-Y)**2).mean(1)
        for l,(a,v) in enumerate(LEVELS):
            T=torch.tensor(np.stack([d["T"][l] for d in D]),dtype=torch.float32); F=torch.tensor(np.stack([d["FT"][l] for d in D]),dtype=torch.float32)
            e=((torch.cat([net(c) for c in T.split(500,1)],1)-F)**2).mean(1); rows+=[dict(fam=fam,k=k,n=n,kind=kind,trial=trial,steps=steps,rep=r,shift=a,level=v,err=float(e[r]),val=float(best[r]),train=float(tr[r]),at=int(at_[r])) for r in range(R)]
    return pd.DataFrame(rows), time.time()-t0
if __name__=="__main__":
    torch.set_num_threads(1); out,cfg=sys.argv[1:3]; os.makedirs(out,exist_ok=True); import multiprocessing as mp
    jobs=json.load(open(cfg))
    def one(j):
        f=f"{out}/"+"_".join(map(str,j))+".csv"
        if os.path.exists(f): return
        d,s=job(*j); d.to_csv(f+".tmp",index=False); os.rename(f+".tmp",f); print(j,f"{s:.0f}s",flush=True)
    with mp.get_context("fork").Pool(4,maxtasksperchild=1) as p: list(p.imap_unordered(one,jobs))
