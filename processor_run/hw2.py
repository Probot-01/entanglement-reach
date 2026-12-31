"""Trained gates with 6, 8 and 12 qubits on a processor (PLAN_HW2.md). Needs only hw2_in.pkl and layout.py beside it.
usage: hw2.py check | fake | submit BACKEND | fetch JOBID | analyse FILE.   submit and fetch read the key from IBM_QUANTUM_TOKEN"""
import sys,os,pickle,numpy as np
SHOTS=1000; COPIES={6:12,8:8,12:6}; CH=24; HERE=os.path.dirname(os.path.abspath(__file__))+'/'
load=lambda:pickle.load(open(HERE+'hw2_in.pkl','rb'))
def circ(N,k,u,ph,th,qc,L):
    K=int(k.rstrip('c'))
    for l in range(2):
        for q in range(N): qc.ry(float(u[l,q]),L[q]); qc.rz(float(ph[l,q]),L[q]); qc.ry(float(th[l,q]),L[q])
        for m in range(N//K):
            for q in range(K if K>2 and k[-1]!='c' else K-1): qc.cx(L[m*K+q],L[m*K+(q+1)%K])
def rings(target):
    """disjoint 12-qubit cells of the heavy-hex lattice, no two of them adjacent, lowest estimated error first; as many as the chip offers, up to 6 (6, 4, 3, 2 or 1, so that 96 inputs divide evenly); the start and direction in each cell are arbitrary"""
    import networkx as nx; G=nx.Graph(); e={}; ro={q[0]:p.error for q,p in target['measure'].items()}
    for q,p in target['cz'].items():
        if p is not None and p.error is not None and p.error<.03: G.add_edge(*q); e[frozenset(q)]=p.error
    C=[]
    for c in nx.minimum_cycle_basis(G):
        if len(c)!=12: continue
        H=G.subgraph(c); o=[min(c)]; o.append(min(H[o[0]])); 
        while len(o)<12: o.append(next(b for b in H[o[-1]] if b not in o))
        C.append((2*sum(-np.log(1-e[frozenset((o[i],o[(i+1)%12]))]) for i in range(12))+sum(-np.log(1-min(ro[q],.49)) for q in o),tuple(o)))
    near=lambda a,b:any(x in b or any(y in b for y in G[x]) for x in a); H=nx.Graph(); H.add_nodes_from(range(len(C))); H.add_edges_from((i,j) for i in range(len(C)) for j in range(i) if not near(C[i][1],C[j][1]))
    Q=list(nx.find_cliques(H)); best=None; want=next((n for n in(6,4,3,2,1) if any(len(q)>=n for q in Q)),0)
    for q in Q:
        if len(q)>=want:
            s=sorted(q,key=lambda i:C[i][0])[:want]; v=sum(C[i][0] for i in s); best=min(best,(v,s)) if best else (v,s)
    if not want: raise SystemExit('no usable 12-qubit cell')
    return [C[i][1] for i in best[1]],[float(np.exp(-C[i][0])) for i in best[1]]
def jobs(target):
    from qiskit import QuantumCircuit; from qiskit.transpiler import generate_preset_pass_manager; from layout import lines
    A=load(); P={}; T=[]; idx=[]
    for N,c in COPIES.items():
        P[N]=rings(target) if N==12 else lines(target,N,c); COPIES[N]=c=len(P[N][0]) if N==12 else c; assert len(P[N][0])==c,(N,len(P[N][0])); pm=generate_preset_pass_manager(3,target=target,seed_transpiler=1,initial_layout=[q for L in P[N][0] for q in L]); O=[]
        for i,w in enumerate(A):
            if w['N']!=N: continue
            for s in range(0,len(w['u']),c):
                qc=QuantumCircuit(N*c,N*c)
                for j in range(c): circ(N,w['k'],w['u'][s+j],w['ph'],w['th'],qc,range(N*j,N*j+N))
                qc.measure(range(N*c),range(N*c)); O.append(qc); idx.append((i,s))
        T+=pm.run(O)
    r=np.random.default_rng(1).permutation(len(T)); return [T[i] for i in r],[idx[i] for i in r],P    # random order, so drift does not favour one gate
def expect(cnt):
    n=0; a=0.
    for b,v in cnt.items(): a=a+v*(1-2*(np.frombuffer(b.replace(' ','')[::-1].encode(),np.uint8).astype(float)-48)); n+=v
    return a/n
def info(T,idx):
    A=load(); o={}
    for q,(i,_) in zip(T,idx): N,k=A[i]['N'],A[i]['k']; o[N,k]=(q.depth(lambda x:x.operation.num_qubits==2),sum(1 for x in q.data if x.operation.num_qubits==2)/COPIES[N])
    return o
def model(w,z):
    """prediction from gate outputs z: linear readout for 8 qubits, temporal network for 6 and 12"""
    S=w['S']; g='' if w['N']==8 else 'g.'; v,b2=S[g+'v'],S[g+'b2']; h=(1+np.tanh(z*v[0]+b2[0]))*w['x']+np.tanh(z*v[1]+b2[1])
    if w['N']==8: return (h@S['h']+S['c'])[:,0]
    B=len(w['y']); D=len(h)//B; t=(np.arange(D)-(D-1)/2)/2.3; x=np.concatenate([h.reshape(B,D,-1),np.broadcast_to(t[None,:,None],(B,D,1))],-1); y=x@S['t.wi']+S['t.bi']
    for l in range(3):
        k=2**l; p=np.pad(y,((0,0),(2*k,0),(0,0))); f=np.concatenate([p[:,:D],p[:,k:D+k],p[:,2*k:]],-1)@S[f't.w.{l}']+S[f't.b.{l}']; y=y+np.maximum((f-S['t.m'][l])/np.sqrt(S['t.v'][l]+1e-5)*S['t.g'][l]+S['t.d'][l],0)
    return (y.mean(1)@S['t.wo']+S['t.bo'])[:,0]
def analyse(f):
    import pandas as pd; A=load(); R=pickle.load(open(f,'rb')); COPIES.update(R['copies']); Z=[np.full_like(w['z'],np.nan) for w in A]; out=[]
    for (i,s),e in zip(R['idx'],R['exp']): N=A[i]['N']; Z[i][s:s+COPIES[N]]=e.reshape(COPIES[N],N)
    for w,z in zip(A,Z):
        assert not np.isnan(z).any(); p0,p1=(model(w,q)*w['b']+w['a'] for q in(w['z'],z)); d=z-w['z']; o=R['info'][w['N'],w['k']]
        out.append(dict(qubits=w['N'],gate=w['k'],rep=w['rep'],rms_z=(d**2).mean()**.5,slope=(z*w['z']).sum()/(w['z']**2).sum(),corr=np.corrcoef(z.ravel(),w['z'].ravel())[0,1],mse_exact=((p0-w['y'])**2).mean(),mse_device=((p1-w['y'])**2).mean(),rms_pred_change=((p1-p0)**2).mean()**.5,depth2=o[0],n2=o[1]))
    t=pd.DataFrame(out); print(t.round(4).to_string()); t.to_csv(f.replace('.pkl','.csv'),index=False)
def service():
    from qiskit_ibm_runtime import QiskitRuntimeService; return QiskitRuntimeService(channel='ibm_quantum_platform',token=os.environ['IBM_QUANTUM_TOKEN'])
if __name__=='__main__':
    c=sys.argv[1]
    if c=='analyse': analyse(sys.argv[2])
    if c=='check':
        for w in load():
            if w['p'] is not None: assert np.allclose(model(w,w['z']),w['p'],atol=2e-3),(w['N'],w['k'],np.abs(model(w,w['z'])-w['p']).max())
            p=model(w,w['z'])*w['b']+w['a']; print(w['N'],w['k'],w['rep'],'inputs',len(w['u']),'mse %.4f of variance %.4f'%(((p-w['y'])**2).mean(),w['y'].var()))
    if c=='fake':
        from qiskit_ibm_runtime.fake_provider import FakeFez; b=FakeFez(); T,idx,P=jobs(b.target); pickle.dump((T,idx,P,dict(COPIES)),open('fake_jobs.pkl','wb')); print('(2-qubit depth, 2-qubit gates per copy)',info(T,idx)); print({N:np.round(p[1],2).tolist() for N,p in P.items()}); d=[q.estimate_duration(b.target,'s') for q in T]; print('circuits',len(T),'longest %.1f microseconds'%(max(d)*1e6),'processor time about %.0f s'%(SHOTS*(sum(d)+len(T)*250e-6)))
    if c=='submit':
        from qiskit_ibm_runtime import SamplerV2; b=service().backend(sys.argv[2]); T,idx,P=jobs(b.target); S=SamplerV2(b); S.options.default_shots=SHOTS; S.options.max_execution_time=480; j=S.run(T); pickle.dump(dict(idx=idx,places=P,copies=dict(COPIES),info=info(T,idx),job=j.job_id(),backend=b.name),open(HERE+'submitted.pkl','wb')); print(j.job_id(),info(T,idx))
    if c=='fetch':
        R=pickle.load(open(HERE+'submitted.pkl','rb')); j=service().job(sys.argv[2]); r=j.result(); R['exp']=[expect(x.data.c.get_counts()) for x in r]; R['metrics']=j.metrics(); pickle.dump(R,open(HERE+'hw_result.pkl','wb')); print(R['metrics'])
