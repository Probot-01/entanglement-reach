"""Trained gates of the carbon-uptake models on a processor (PLAN_HW.md).
usage: hw.py build | fake | submit BACKEND | fetch JOBID | analyse FILE"""
import sys,os,json,numpy as np
sys.path.insert(0,'/root/r1'); KIND=('1','2','6c','6'); REP=(0,1); PLACES=96; SHOTS=1000; LINES=12
def build():
    import torch,pandas as pd,loader,pick3 as P,train3 as T,exp1 as E
    d=pd.read_csv('/root/r1/../w/flux_test.csv'); r=np.random.default_rng(20261230); pl=np.sort(r.choice(np.sort(d.place.unique()),PLACES,False)); ix=np.array([r.choice(np.where(d.place==p)[0]) for p in pl]); X,y,g,s=loader.unseen('flux'); X,y=X[ix],y[ix]; o=T.order('flux',P.load('flux')['names']); W={}
    for k in KIND:
        F=[torch.load((('/mnt/project-files/gate-pilot/part2-exp5-fresh/runs/' if k!='6c' else '/root/r1/runs/')+f'flux_1600_tcn_{k}_{t}.pt'),weights_only=False) for t in range(3)]
        for q in REP:
            D=min(F,key=lambda D:D['val'][q]); t=D['job'][4]; m=T.Net('tcn',k,t,8,2); m.load_state_dict(D['state']); m.eval(); x=np.clip((X[:,:,o]-D['mu'][q])/D['sd'][q],-8,8).reshape(-1,6); w=D['state']['g.w'][q].numpy(); u=2*np.arctan(x)[:,None]*w[None]
            full=torch.zeros(20,PLACES,8,6); full[q]=torch.tensor(x.reshape(PLACES,8,6),dtype=torch.float32)
            with torch.no_grad(): z=T.Gate.apply(torch.tensor(np.broadcast_to(u,(20,)+u.shape).copy(),dtype=torch.float32),m.g.ph,m.g.th,*T.spec(k))[q].numpy(); p=m(full)[q].numpy()
            W[f'{k}|{q}']=dict(u=u,ph=D['state']['g.ph'][q].numpy(),th=D['state']['g.th'][q].numpy(),z=z,p=p,trial=t,a=D['a'][q],b=D['b'][q],x=x)
    import pickle; pickle.dump(dict(W=W,y=y,places=pl,rows=ix),open('hw_in.pkl','wb')); print({k:v['trial'] for k,v in W.items()},'circuits',len(W)*PLACES*8//LINES)
def circ(k,u,ph,th,qc,L,bits):
    from qiskit.circuit import QuantumCircuit
    K=int(k[0])
    for l in range(2):
        for q in range(6): qc.ry(float(u[l,q]),L[q]); qc.rz(float(ph[l,q]),L[q]); qc.ry(float(th[l,q]),L[q])
        for m in range(6//K):
            for q in range(K if K>2 and k[-1]!='c' else K-1): qc.cx(L[m*K+q],L[m*K+(q+1)%K])
def jobs(target,cal):
    """12 copies of the gate side by side on disjoint lines of six qubits, one input per line"""
    import pickle; from qiskit import QuantumCircuit; from qiskit.transpiler import generate_preset_pass_manager; from layout import lines
    A=pickle.load(open('hw_in.pkl','rb')); Ls,c=lines(target,6,LINES); assert len(Ls)==LINES; out=[]; idx=[]
    pm=generate_preset_pass_manager(3,target=target,seed_transpiler=1,initial_layout=[q for L in Ls for q in L])
    for key,w in A['W'].items():
        k=key.split('|')[0]; n=len(w['u'])
        for s in range(0,n,LINES):
            qc=QuantumCircuit(6*LINES,6*LINES)
            for j in range(LINES): circ(k,w['u'][s+j],w['ph'],w['th'],qc,range(6*j,6*j+6),None)
            qc.measure(range(6*LINES),range(6*LINES)); out.append(qc); idx.append((key,s))
    r=np.random.default_rng(1).permutation(len(out)); out=[out[i] for i in r]; idx=[idx[i] for i in r]   # random order, so drift does not favour one gate
    T=pm.run(out); return T,idx,Ls,c
def expect(cnt):
    a=np.zeros(6*LINES); n=0
    for b,v in cnt.items(): b=b.replace(' ','')[::-1]; a+=v*(1-2*np.frombuffer(b.encode(),np.uint8).astype(float)+96); n+=v
    return a/n
def analyse(f):
    import pickle,torch,train3 as T; A=pickle.load(open('hw_in.pkl','rb')); R=pickle.load(open(f,'rb')); y=A['y']; Z={k:np.zeros_like(w['z']) for k,w in A['W'].items()}; 
    for (key,s),e in zip(R['idx'],R['exp']): Z[key][s:s+LINES]=e.reshape(LINES,6)
    out=[]
    for key,w in A['W'].items():
        k,q=key.split('|'); q=int(q); D=torch.load(('/mnt/project-files/gate-pilot/part2-exp5-fresh/runs/' if k!='6c' else '/root/r1/runs/')+f"flux_1600_tcn_{k}_{w['trial']}.pt",weights_only=False); m=T.Net('tcn',k,w['trial'],8,2); m.load_state_dict(D['state']); m.eval()
        def pred(z):
            g=m.g; z=torch.tensor(z,dtype=torch.float32); a,t=torch.tanh(z*g.v[q,0]+g.b2[q,0]),torch.tanh(z*g.v[q,1]+g.b2[q,1]); h=((1+a)*torch.tensor(w['x'],dtype=torch.float32)+t).view(PLACES,8,6); F=torch.zeros(20,PLACES,8,7); F[q]=torch.cat([h,m.time.view(1,-1,1).expand(PLACES,-1,1)],-1)
            with torch.no_grad(): return m.t(F)[q].numpy()*w['b']+w['a']
        p0,p1=pred(w['z']),pred(Z[key]); assert np.allclose(p0,w['p']*w['b']+w['a'],atol=1e-3); d=Z[key]-w['z']
        out.append(dict(gate=k,rep=q,rms_z=float((d**2).mean()**.5),slope=float((Z[key]*w['z']).sum()/(w['z']**2).sum()),corr=float(np.corrcoef(Z[key].ravel(),w['z'].ravel())[0,1]),mse_exact=float(((p0-y)**2).mean()),mse_device=float(((p1-y)**2).mean()),rms_pred_change=float(((p1-p0)**2).mean()**.5),depth2=R['depth2'][k],n2=R['n2'][k]))
    import pandas as pd; t=pd.DataFrame(out); print(t.round(4).to_string()); t.to_csv(f.replace('.pkl','.csv'),index=False)
def info(T,idx):
    d,n={},{}
    for q,(key,_) in zip(T,idx): k=key.split('|')[0]; d[k]=q.depth(lambda i:i.operation.num_qubits==2); n[k]=sum(1 for i in q.data if i.operation.num_qubits==2)/LINES
    return d,n
if __name__=='__main__':
    import pickle; c=sys.argv[1]
    if c=='build': build()
    if c=='analyse': analyse(sys.argv[2])
    if c=='fake':   # each line of six simulated alone with the calibrated errors (12 lines at once are too large to simulate)
        from qiskit_ibm_runtime.fake_provider import FakeFez; b=FakeFez(); T,idx,Ls,p=jobs(b.target,None); d,n=info(T,idx); print('lines',np.round(p,3),'2q depth',d,'2q gates per copy',n,'circuits',len(T)); dur=np.mean([q.estimate_duration(b.target,'s') for q in T[:20]]); print('mean circuit time',dur,'s; processor time about',len(T)*SHOTS*(dur+250e-6),'s'); pickle.dump((idx,Ls,p,d,n),open('fake_info.pkl','wb'))
    if c=='submit':
        from qiskit_ibm_runtime import QiskitRuntimeService,SamplerV2; s=QiskitRuntimeService(channel='ibm_quantum_platform',token=os.environ['IBM_QUANTUM_TOKEN']); b=s.backend(sys.argv[2]); T,idx,Ls,p=jobs(b.target,None); d,n=info(T,idx); S=SamplerV2(b); S.options.default_shots=SHOTS; S.options.max_execution_time=420; j=S.run(T); pickle.dump(dict(idx=idx,lines=Ls,est=p,depth2=d,n2=n,job=j.job_id(),backend=b.name),open('submitted.pkl','wb')); print(j.job_id(),d,n)
    if c=='fetch':
        from qiskit_ibm_runtime import QiskitRuntimeService; s=QiskitRuntimeService(channel='ibm_quantum_platform',token=os.environ['IBM_QUANTUM_TOKEN']); R=pickle.load(open('submitted.pkl','rb')); j=s.job(sys.argv[2]); r=j.result(); R['exp']=[expect(x.data.c.get_counts()) for x in r]; R['metrics']=j.metrics(); pickle.dump(R,open('hw_result.pkl','wb')); print(R['metrics'])
