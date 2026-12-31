import ctypes,numpy as np,torch,os
C=ctypes.CDLL(os.path.dirname(os.path.abspath(__file__))+'/gate2.so').run2; p=lambda t:ctypes.c_void_p(t.data_ptr() if t is not None else None)
def spec(kind):   # '6' ring, '6c' chain, '6z' second design -> (K, mode)
    return (int(kind[:-1]),dict(c=1,z=2)[kind[-1]]) if kind[-1] in 'cz' else (int(kind),0)
class Gate(torch.autograd.Function):
    @staticmethod
    def forward(x,u,ph,th,K,mode):
        u,ph,th=(t.detach().contiguous() for t in(u,ph,th)); R,B,L,N=u.shape; z=torch.empty(R,B,N); C(R,B,L,N,K,mode,p(u),p(ph),p(th),p(z),None,None,None,None); x.save_for_backward(u,ph,th); x.K=K; x.mode=mode; return z
    @staticmethod
    def backward(x,G):
        u,ph,th=x.saved_tensors; R,B,L,N=u.shape; G=G.contiguous(); z=torch.empty(R,B,N); a,b,c=torch.empty_like(u),torch.zeros_like(ph),torch.zeros_like(th); C(R,B,L,N,x.K,x.mode,p(u),p(ph),p(th),p(z),p(G),p(a),p(b),p(c)); return a,b,c,None,None
