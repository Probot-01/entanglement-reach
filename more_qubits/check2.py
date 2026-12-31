import torch,numpy as np,time,sys
from qgate2 import Gate,spec
from qiskit.quantum_info import Statevector
from qiskit import QuantumCircuit
torch.manual_seed(0)
for N,kind in((6,'6'),(6,'6c'),(6,'3c'),(6,'6z'),(6,'2z'),(8,'8z'),(8,'4'),(12,'12'),(12,'4c')):
    K,mo=spec(kind); u,ph,th=torch.randn(1,3,2,N)*2,torch.randn(1,2,N),torch.randn(1,2,N); z=Gate.apply(u,ph,th,K,mo); e=0
    for b in range(3):
        c=QuantumCircuit(N)
        for l in range(2):
            for q in range(N):
                c.ry(float(u[0,b,l,q]),q)
                if mo<2: c.rz(float(ph[0,l,q]),q); c.ry(float(th[0,l,q]),q)
            for m in range(N//K):
                if mo<2: [c.cx(m*K+q,m*K+(q+1)%K) for q in range(K if K>2 and mo==0 else K-1)]
                else: [c.cz(m*K+q,m*K+s) for q in range(K) for s in range(q)]
            if mo==2: [(c.rz(float(ph[0,l,q]),q),c.ry(float(th[0,l,q]),q)) for q in range(N)]
        P=Statevector(c).probabilities(); i=np.arange(2**N); e=max(e,max(abs(sum(P*(1-2*((i>>q)&1)))-float(z[0,b,q])) for q in range(N)))
    # gradient check against finite differences
    w=torch.randn(1,3,N); T=[t.clone().requires_grad_() for t in(u,ph,th)]; (Gate.apply(*T,K,mo)*w).sum().backward(); g=0
    for i,t in enumerate((u,ph,th)):
        for _ in range(4):
            k=tuple(int(torch.randint(0,s,())) for s in t.shape); h=.02; a,b=t.clone(),t.clone(); a[k]+=h; b[k]-=h; A=[u,ph,th]; f=lambda y:float((Gate.apply(*[y if j==i else A[j] for j in range(3)],K,mo)*w).sum()); g=max(g,abs((f(a)-f(b))/2/h-float(T[i].grad[k])))
    print(N,kind,'qiskit diff %.1e grad diff %.1e'%(e,g))
for N,k in((6,'6'),(8,'8'),(12,'12'),(12,'6')):
    K,mo=spec(k); u=torch.randn(10,64,2,N,requires_grad=True); ph,th=torch.randn(10,2,N,requires_grad=True),torch.randn(10,2,N,requires_grad=True); t=time.time(); [Gate.apply(u,ph,th,K,mo).sum().backward() for _ in range(3)]; print(N,k,'640 states, s/step',(time.time()-t)/3)
