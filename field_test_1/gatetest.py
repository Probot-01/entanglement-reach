"""Fast gate against the circuit code of experiments 1 and 2: same outputs, same gradients; and speed."""
import torch,time,exp1 as E; from qgate import Gate
torch.set_num_threads(1); E.R=20; torch.manual_seed(1); x=torch.randn(20,1600,6)
for k in('1','2','3','6','mix'):
    n=E.Net(k,1,2); 
    for q in(n.ph,n.th): q.data=torch.randn_like(q)*2
    T=torch.randn(20,1600,6); t=time.time(); z=n.z(x); (z*T).sum().backward(); t1=time.time()-t; g=[q.grad.clone() for q in(n.w,n.ph,n.th)]; n.zero_grad()
    t=time.time(); a=E.at(x); u=torch.einsum('rbi,rlij->rblj',a,n.w) if k=='mix' else a[:,:,None]*n.w[:,None]; y=Gate.apply(u,n.ph,n.th,1 if k=='mix' else int(k)); (y*T).sum().backward(); t2=time.time()-t
    print(k,'output diff %.1e'%(z-y).abs().max(),'relative gradient diff',['%.1e'%((a-b.grad).abs().max()/a.abs().max()) for a,b in zip(g,(n.w,n.ph,n.th))],'old %.2fs new %.3fs'%(t1,t2))
