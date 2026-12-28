import sys,torch,time,numpy as np; import exp1 as E; a=sys.argv; sys.argv=['x']; import old
torch.set_num_threads(4); x=torch.randn(30,50,6)
for kd in ("1","2","3","6","mix","1L3"):
    torch.manual_seed(0); A=E.Net(kd,0,1); B=old.Net(kd,"gate")
    with torch.no_grad():
        for n in ("w","ph","th","v","b2","h","c"):
            with torch.no_grad(): getattr(A,n).copy_(getattr(B,n)+(.7*torch.randn_like(getattr(B,n)))); getattr(B,n).copy_(getattr(A,n))
        d=(A(x)-B(x)).abs().max().item()
    print(kd,"new vs old circuit max diff",d,"params",sum(p.numel() for p in A.parameters())//30)
# order limit: mixed difference over inputs in different blocks must vanish
for kd,k in (("1",1),("2",1),("3",1),("6",1),("prod",2),("prod",3),("mix",1)):
    A=E.Net(kd,0,k).double()
    if hasattr(A,"Z"): A.Z=A.Z.double()
    with torch.no_grad():
        for p in A.parameters(): p.add_(.7*torch.randn_like(p))
        x=torch.randn(30,1,6).double(); y=torch.randn(30,1,6).double(); torch.set_default_dtype(torch.float64)
        def mix(S):
            t=0
            for b in range(2**len(S)):
                z=x.clone(); s=1
                for j,i in enumerate(S):
                    if b>>j&1: z[...,i]=y[...,i]; s=-s
                t=t+s*A(z)
            return t.abs().max().item()
        print(kd,k,{S:f"{mix(S):.1e}" for S in ((0,1),(1,2),(2,3),(0,1,2),(3,4,5),(0,1,2,3))}); torch.set_default_dtype(torch.float32)
for kd in ("tanh","prod","none","plain"): print(kd,[sum(p.numel() for p in E.Net(kd,t,k).parameters())//30 for t,k in ((0,1),(1,2),(2,3))])
D=E.data("rough",3,400,0,1); print("target variance",[round(float(np.var(E.data(f,k,400,r,1)["FT"][0])),2) for f in("copy","rough") for k in(1,2,3) for r in range(3)])
torch.set_num_threads(1)
for kd in ("6","3","1","prod"):
    A=E.Net(kd,0,3); x=torch.randn(30,200,6); t=time.time()
    for _ in range(15): (A(x)**2).sum().backward()
    print(kd,(time.time()-t)/15,"s/step")
