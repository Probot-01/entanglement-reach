"""Can six qubits carry three inputs twice? Checks which input pairs/triples each entangling block can combine, on the untrained circuit. No barley outcome is read."""
import torch,itertools,exp1 as E
torch.manual_seed(0); torch.set_default_dtype(torch.float64); E.R=5
def order(net,S,B=400):   # mixed difference over the inputs in S; zero means the gate cannot combine them
    x,y=torch.randn(5,B,3),torch.randn(5,B,3); o=0
    for b in itertools.product((0,1),repeat=len(S)):
        q=x.clone()
        for i,s in zip(b,S):
            if i: q[...,s]=y[...,s]
        o=o+(-1)**sum(b)*net.z(torch.cat([q,q],-1))
    return o.abs().amax((0,1))
for K in('1','2','3','6'):
    n=E.Net(K,1,3).double(); n.ph.data=torch.randn_like(n.ph); n.th.data=torch.randn_like(n.th)
    print('K',K,{S:[float(f'{v:.0e}') for v in order(n,S)] for S in((0,1),(0,2),(1,2),(0,1,2))})
