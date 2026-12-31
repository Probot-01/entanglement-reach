import numpy as np,torch,noise3 as V,exp1 as E
E.R=3; r=np.random.default_rng(1); torch.manual_seed(1)
def app(s,q,U,K): s=np.moveaxis(s.reshape((2,)*K),q,0); return np.moveaxis(np.tensordot(U,s,1),0,q).ravel()
Ry=lambda t:np.array([[np.cos(t/2),-np.sin(t/2)],[np.sin(t/2),np.cos(t/2)]],complex); Rz=lambda t:np.diag([np.exp(-.5j*t),np.exp(.5j*t)])
CX=lambda c,t,K:(lambda P:P)(np.array([[1. if j==(i^(1<<(K-1-t)) if (i>>(K-1-c))&1 else i) else 0. for j in range(2**K)] for i in range(2**K)]))
for kind in('6','3','2','1','mix'):
    g=E.Net(kind,0,1); g.ph.data=torch.randn_like(g.ph)*2; g.th.data=torch.randn_like(g.th)*2; f=torch.randn(3,4,6); p,z,K=V.probs(g,kind,f); worst=0
    for R in range(3):
        for b in range(4):
            a=2*np.arctan(f[R,b].numpy().astype(float))
            for m in range(6//K):
                s=np.zeros(2**K,complex); s[0]=1
                for l in range(2):
                    w=g.w[R,l].detach().numpy().astype(float); u=a@w if kind=='mix' else a*w
                    for q in range(K): i=m*K+q; s=app(s,q,Ry(u[i]),K); s=app(s,q,Rz(float(g.ph[R,l,i])),K); s=app(s,q,Ry(float(g.th[R,l,i])),K)
                    for j in range(K if K>2 else K-1): s=CX(j,(j+1)%K,K)@s
                worst=max(worst,np.abs(abs(s)**2-p[R,b,m]).max())
    print(kind,'largest difference in any outcome probability %.1e'%worst)
