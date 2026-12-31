"""Experiment 3 training. Training groups only. usage: train3.py OUTDIR JOBS.json [workers]    job = [dataset, n, net, kind, trial, steps, batch]
One job trains the 20 repeats side by side (own rows, own starting weights) for one gate, one network and one tuning trial, and saves the weights with the best validation error."""
import sys,os,json,time,math,numpy as np,torch
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); import exp1 as E,pick3 as P; from qgate2 import Gate,spec
R=20; E.R=R; HERE=os.path.dirname(os.path.abspath(__file__)); PK=json.load(open(HERE+'/PICKS.json')); Q=torch.nn.Parameter; CH=24
def order(name,names):
    if name.startswith('barley'): return [0,1,2,0,1,2]
    if name.startswith('sim'): return list(range(6))
    return [names.index(q) for q in PK[name.split(':')[0]]['qubit_order']]
def pickK(name): return PK['barley'][name[7:]]['K'] if name.startswith('barley') else PK[name.split(':')[0]]['K']
def pack(name,n):
    """rows, scaling and targets of the 20 repeats; every repeat has the same number of rows"""
    D=P.load(name); o=order(name,D['names']); X=D['X'][:,:,o]; r=[]; P.NTR=n; tr=[P.repeat(D,name,s) for s in range(R)]; m=min(len(t[0]) for t in tr); vn=min(max(n//4,100),min(len(t[1]) for t in tr))
    for s,(I,Va,aside) in enumerate(tr):
        g=np.random.default_rng([4,s]); I=g.permutation(I)[:m]; Va=g.permutation(P.even(g,Va,D['hold'],vn))[:vn]; mu,sd=X[I].mean((0,1)),X[I].std((0,1))+1e-9; a,b=D['y'][I].mean(),D['y'][I].std(); z=lambda i:np.clip((X[i]-mu)/sd,-8,8)
        r.append(dict(I=I,V=Va,mu=mu,sd=sd,a=a,b=b,X=z(I),Y=(D['y'][I]-a)/b,Xv=z(Va),Yv=(D['y'][Va]-a)/b))
    return r
class TCN(torch.nn.Module):     # Part 1's past-only TCN: 1x1 layer, three residual layers with dilation 1, 2, 4, batch normalisation, average over dates. 20 copies side by side.
    def __init__(s,c):
        super().__init__(); u=lambda *z,f:Q((torch.rand(R,*z)*2-1)/math.sqrt(f)); h=CH; s.wi,s.bi=u(c,h,f=c),u(1,h,f=c); s.w=torch.nn.ParameterList([u(3*h,h,f=3*h) for _ in range(3)]); s.b=torch.nn.ParameterList([u(1,h,f=3*h) for _ in range(3)])
        s.g=Q(torch.ones(3,R,1,h)); s.d=Q(torch.zeros(3,R,1,h)); s.register_buffer('m',torch.zeros(3,R,1,h)); s.register_buffer('v',torch.ones(3,R,1,h)); s.wo,s.bo=u(h,1,f=h),u(1,1,f=h)
    def forward(s,x):
        B,T,c=x.shape[1:]; v=(x.reshape(R,B*T,c)@s.wi+s.bi)
        for l in range(3):
            q=v.view(R,B,T,CH); k=2**l; z=torch.nn.functional.pad(q,(0,0,2*k,0)); f=torch.cat([z[:,:,:T],z[:,:,k:T+k],z[:,:,2*k:]],-1).view(R,B*T,3*CH)@s.w[l]+s.b[l]
            if s.training:
                m,w=f.mean(1,keepdim=True),f.var(1,keepdim=True,unbiased=False)
                with torch.no_grad(): s.m[l].lerp_(m,.1); s.v[l].lerp_(w*B*T/(B*T-1),.1)
            else: m,w=s.m[l],s.v[l]
            v=v+torch.relu((f-m)/torch.sqrt(w+1e-5)*s.g[l]+s.d[l])
        return (v.view(R,B,T,CH).mean(2)@s.wo+s.bo)[...,0]
class Net(torch.nn.Module):
    def __init__(s,net,kind,trial,T,K):
        super().__init__(); s.net,s.kind,s.T=net,kind,T; s.time=(torch.arange(T)-(T-1)/2)/2.3
        if net=='plain': W=E.WIDTH[trial]; N=6*T; s.w1,s.b1=Q(torch.randn(R,N,W)/N**.5),Q(.5*torch.randn(R,1,W)); s.w2,s.b3=Q(torch.randn(R,W,W)/W**.5),Q(.5*torch.randn(R,1,W)); s.h,s.c=Q(.1*torch.randn(R,W,1)),Q(torch.zeros(R,1,1)); return
        s.g=E.Net(kind if kind[-1] not in 'cz' else '6',trial,K); s.g.h=s.g.c=None
        if net=='tcn': s.t=TCN(13)
        else: s.h,s.c=Q(.1*torch.randn(R,12*T,1)),Q(torch.zeros(R,1,1))
    def gate(s,x):
        g=s.g; k=s.kind
        if k=='none': return x
        if k=='tanh': o=torch.tanh(torch.tanh(x@g.w+g.b)@g.v+g.b2.view(R,1,12)); A,T=o[...,:6],o[...,6:]
        else:
            if k=='prod': z=g.z(x)
            else: a=E.at(x); u=torch.stack([a@g.w[:,l] for l in range(2)],2) if k=='mix' else a[:,:,None]*g.w[:,None]; u=u+torch.stack([g.o.expand(-1,a.shape[1],-1),torch.zeros_like(a)],2) if k=='1b' else u; z=Gate.apply(u,g.ph,g.th,*((1,0) if k in('mix','1b') else spec(k)))
            A,T=torch.tanh(z*g.v[:,None,0]+g.b2[:,None,0]),torch.tanh(z*g.v[:,None,1]+g.b2[:,None,1])
        return (1+A)*x+T
    def forward(s,x):          # x: repeats, rows, dates, 6
        B=x.shape[1]
        if s.net=='plain': q=x.reshape(R,B,-1); return (torch.tanh(torch.tanh(q@s.w1+s.b1)@s.w2+s.b3)@s.h+s.c)[...,0]
        q=s.gate(x.reshape(R,B*s.T,12)).view(R,B,s.T,12); return s.t(torch.cat([q,s.time.view(1,1,-1,1).expand(R,B,-1,1)],-1)) if s.net=='tcn' else (q.reshape(R,B,-1)@s.h+s.c)[...,0]
def job(name,n,net,kind,trial,steps,batch):
    t0=time.time(); D=pack(name,n); t=lambda k:torch.tensor(np.stack([d[k] for d in D]),dtype=torch.float32); X,Y,V,U=map(t,('X','Y','Xv','Yv')); torch.manual_seed(1000*trial+7); f=Net(net,kind,trial,X.shape[2],pickK(name)); lr=.01 if net=='plain' else E.LR[trial]; G=torch.Generator().manual_seed(trial)
    opt=torch.optim.Adam([p for p in f.parameters() if p is not None],lr); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr/20); best=torch.full((R,),9e9); at=torch.zeros(R); S=f.state_dict(); keep={k:v.clone() for k,v in S.items()}; dim=lambda k:1 if k in('t.g','t.d','t.m','t.v') else 0
    for it in range(1,steps+1):
        j=torch.randint(0,X.shape[1],(min(batch,X.shape[1]),),generator=G); opt.zero_grad(); ((f(X[:,j])-Y[:,j])**2).mean(1).sum().backward(); opt.step(); sch.step()
        if it%25==0:
            f.eval()
            with torch.no_grad():
                v=((f(V)-U)**2).mean(1); b=v<best; best[b]=v[b]; at[b]=it
                for k,q in f.state_dict().items(): (keep[k][:,b].copy_(q[:,b]) if False else keep[k].__setitem__((slice(None),b),q[:,b])) if dim(k) else keep[k].__setitem__(b,q[b])
            f.train()
    return dict(job=[name,n,net,kind,trial,steps,batch],state=keep,val=best.numpy(),at=at.numpy(),mu=[d['mu'] for d in D],sd=[d['sd'] for d in D],a=[d['a'] for d in D],b=[d['b'] for d in D],rows=X.shape[1]),time.time()-t0
def fname(j): return '_'.join(map(str,j[:5])).replace(':','-').replace('=','')+'.pt'
if __name__=='__main__':
    torch.set_num_threads(1); out,cfg=sys.argv[1:3]; os.makedirs(out,exist_ok=True); import multiprocessing as mp; J=[j for j in json.load(open(cfg)) if not os.path.exists(f'{out}/{fname(j)}')]
    def one(j):
        d,s=job(*j); p=f'{out}/{fname(j)}'; torch.save(d,p+'.tmp'); os.rename(p+'.tmp',p); print(*j,'val %.4f'%d['val'].mean(),'at',int(np.median(d['at'])),f'{s:.0f}s',flush=True)
    with mp.get_context('fork').Pool(int((sys.argv[3:] or [4])[0]),maxtasksperchild=1) as p: list(p.imap_unordered(one,J))
    print('DONE',len(os.listdir(out)))
