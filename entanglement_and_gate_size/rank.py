import torch,exp1 as E; E.SLOW=True; E.R=1; torch.set_default_dtype(torch.float64); from torch.func import functional_call,jacrev
class W(torch.nn.Module):
    def __init__(s,n): super().__init__(); s.n=n
    def forward(s,x): return (s.n.z(x)@s.n.h+s.n.c)[...,0]
for part in('circuit','gate'):
    for k in('1','1b','1L3','2','3','6','mix'):
        o=[]
        for s in range(4):
            torch.manual_seed(s); net=E.Net(k,0,1); m=W(net) if part=='circuit' else net
            P={n:torch.randn_like(p) for n,p in m.named_parameters() if part=='gate' or n.split('.')[-1] not in('v','b2')}; full=dict(m.named_parameters()); x=torch.randn(1,800,6)
            J=jacrev(lambda q:functional_call(m,{**full,**q},(x,))[0])(P); J=torch.cat([v.reshape(800,-1) for v in J.values()],1); J=J/J.norm(dim=0).clamp_min(1e-30); sv=torch.linalg.svdvals(J); sv=sv/sv[0]; r=int((sv>1e-10).sum()); o.append((r,f"{sv[r-1]:.0e}/{sv[r] if r<len(sv) else 0:.0e}"))
        print(part,k,'raw',J.shape[1],'directions (last kept / first dropped singular value)',o)
