"""pick disjoint 6-qubit lines on a heavy-hex device with the lowest estimated error"""
import networkx as nx,numpy as np
def lines(target,n=6,want=12,gate='cz'):
    G=nx.Graph(); e={}
    for q,p in target[gate].items():
        if p is not None and p.error is not None and p.error<.03: G.add_edge(*q); e[frozenset(q)]=p.error
    ro={q[0]:p.error for q,p in target['measure'].items()}; P=[]
    def walk(path):
        if len(path)==n: P.append(tuple(path)); return
        for b in G[path[-1]]:
            if b not in path: walk(path+[b])
    for v in G: walk([v])
    cost=lambda p:2*sum(-np.log(1-e[frozenset(x)]) for x in zip(p,p[1:]))+sum(-np.log(1-min(ro[q],.49)) for q in p)
    P=sorted({min(p,p[::-1]) for p in P},key=cost); used=set(); out=[]
    for p in P:       # keep one idle qubit between lines to limit crosstalk
        if any(q in used for q in p): continue
        out.append(p); used|=set(p)|{b for q in p for b in G[q]}
        if len(out)==want: break
    return out,[float(np.exp(-cost(p))) for p in out]
if __name__=='__main__':
    from qiskit_ibm_runtime.fake_provider import FakeFez
    L,c=lines(FakeFez().target); print(len(L),L[:3],np.round(c,3))
