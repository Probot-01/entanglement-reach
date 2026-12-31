import ctypes,numpy as np,torch,os
C=ctypes.CDLL(os.path.dirname(os.path.abspath(__file__))+'/gate.so').run; p=lambda t:ctypes.c_void_p(t.data_ptr() if t is not None else None)
class Gate(torch.autograd.Function):
    @staticmethod
    def forward(x,u,ph,th,K):
        u,ph,th=(t.detach().contiguous() for t in(u,ph,th)); R,B,L,N=u.shape; z=torch.empty(R,B,N); C(R,B,L,N,K,p(u),p(ph),p(th),p(z),None,None,None,None); x.save_for_backward(u,ph,th); x.K=K; return z
    @staticmethod
    def backward(x,G):
        u,ph,th=x.saved_tensors; R,B,L,N=u.shape; G=G.contiguous(); z=torch.empty(R,B,N); a,b,c=torch.empty_like(u),torch.zeros_like(ph),torch.zeros_like(th); C(R,B,L,N,x.K,p(u),p(ph),p(th),p(z),p(G),p(a),p(b),p(c)); return a,b,c,None
