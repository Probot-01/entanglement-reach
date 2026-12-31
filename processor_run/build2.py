"""inputs for the processor job: six, eight and twelve qubits (PLAN_HW2.md). Run once here; hw2.py then needs only hw2_in.pkl"""
import sys,pickle,numpy as np
A=pickle.load(open('hw_in.pkl','rb')); E=[]
def state(D,q): return {k:v[:,q].numpy() if k in('t.g','t.d','t.m','t.v') else v[q].numpy() for k,v in D['state'].items()}
which=sys.argv[1]
if which=='6':
    import torch
    for key,w in A['W'].items():
        k,q=key.split('|'); D=torch.load(('/mnt/project-files/gate-pilot/part2-exp5-fresh/runs/' if k!='6c' else '/root/r1/runs/')+f"flux_1600_tcn_{k}_{w['trial']}.pt",weights_only=False); E.append(dict(N=6,k=k,rep=int(q),u=w['u'],ph=w['ph'],th=w['th'],z=w['z'],x=w['x'],S=state(D,int(q)),a=w['a'],b=w['b'],y=A['y'],p=w['p']))
if which=='12':
    sys.path.insert(0,'/root/q12'); import os; os.chdir('/root/q12'); import torch,loader,pick3 as P,train3 as T; X,y,g,s=loader.unseen('flux'); X,y=X[A['rows']],y[A['rows']]; assert np.allclose(y,A['y']); o=T.order('flux',P.load('flux')['names'])
    for k in('1','2','12'):
        F=[torch.load(f'runs/flux_1600_tcn_{k}_{t}.pt',weights_only=False) for t in range(3)]
        for q in(0,1):
            D=min(F,key=lambda D:D['val'][q]); t=D['job'][4]; m=T.Net('tcn',k,t,1,2); m.load_state_dict(D['state']); m.eval(); x=np.clip((X[:,:,o]-D['mu'][q])/D['sd'][q],-8,8).reshape(-1,12); S=state(D,q); u=2*np.arctan(x)[:,None]*S['g.w'][None]; full=torch.zeros(20,len(x),1,12); full[q]=torch.tensor(x[:,None],dtype=torch.float32)
            with torch.no_grad(): z=T.Gate.apply(torch.tensor(np.broadcast_to(u,(20,)+u.shape).copy(),dtype=torch.float32),m.g.ph,m.g.th,*T.spec(k))[q].numpy(); p=m(full)[q].numpy()
            E.append(dict(N=12,k=k,rep=q,u=u,ph=S['g.ph'],th=S['g.th'],z=z,x=x,S=S,a=D['a'][q],b=D['b'][q],y=y,p=p))
    os.chdir('/root/hw2')
if which=='8':
    import os; os.environ['SIM_N']='8'; import torch,sim6 as M
    for k in('1','2','4','8'):
        F=[pickle.load(open(f'm8_{k}_{t}.pkl','rb')) for t in range(3)]
        for q in(0,1):
            D=min(F,key=lambda D:D['val'][q]); S={a:v[q] for a,v in D['S'].items()}; x=D['T'][q]; u=2*np.arctan(x)[:,None]*S['w'][None]; t=lambda a:torch.tensor(np.broadcast_to(a,(30,)+a.shape).copy(),dtype=torch.float32); z=M.Gate.apply(t(u),t(S['ph']),t(S['th']),*M.spec(k))[0].numpy(); E.append(dict(N=8,k=k,rep=q,u=u,ph=S['ph'],th=S['th'],z=z,x=x,S=S,a=0.,b=1.,y=D['F'][q],p=None))
pickle.dump(E,open(f'in{which}.pkl','wb')); print(which,len(E),[e['u'].shape for e in E][:3])
