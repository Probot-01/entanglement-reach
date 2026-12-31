"""Independent check of score5.py: own scoring code and the old slow circuit. usage: recheck.py RUNS SCORES.csv.gz   Compares per-place errors of the chosen trials (TCN, both sizes, K=1b, 2, 6)."""
import sys,json,glob,numpy as np,pandas as pd,torch,exp1 as E,pick5,train3 as T
torch.set_num_threads(4); E.SLOW=True; runs,sc=sys.argv[1:3]; S=pd.read_csv(sc,dtype={'kind':str,'group':str,'sub':str}); S=S[(S['where']=='unseen')&(S.net=='tcn')&S.kind.isin(['1b','2','6'])]; PK=json.load(open('PICKS.json')); worst=0; A=[]
def slowgate(net,x):   # gate with the old circuit code, instead of the fast one inside train3
    g=net.g; z=g.z(x); a=torch.tanh(z*g.v[:,None,0]+g.b2[:,None,0]); t=torch.tanh(z*g.v[:,None,1]+g.b2[:,None,1]); return x*(1+a)+t
for q in('fert','flux'):
    d=pd.read_csv(f'/root/w/{q}_test.csv'); sub=d.site.astype(str) if q=='flux' else d.place.astype(str); keep=sorted(sub.unique())[::(20 if q=='flux' else 2)]; m=sub.isin(keep).values; d,sub=d[m],sub[m].values; V=PK[q]['qubit_order']
    X=np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in V],-1) if q=='flux' else np.stack([d[v].values for v in V],-1)[:,None].astype(float); y=d.y.values
    for n in(400,1600):
        for k in('1b','2','6'):
            e=S[(S.name==q)&(S.n==n)&(S.kind==k)] if False else S[(S['name']==q)&(S.n==n)&(S.kind==k)]
            for tr in sorted(e.trial.unique()):
                D=torch.load(f'{runs}/{q}_{n}_tcn_{k}_{tr}.pt',weights_only=False); net=T.Net('tcn',k,tr,X.shape[1],T.pickK(q)); net.load_state_dict(D['state']); net.eval(); net.gate=lambda x,net=net:slowgate(net,x)
                for r in e[e.trial==tr].rep.unique():
                    x=torch.tensor(np.clip((X-D['mu'][r])/D['sd'][r],-8,8),dtype=torch.float32)[None].expand(20,-1,-1,-1)
                    with torch.no_grad(): p=net(x)[r].numpy()*D['b'][r]+D['a'][r]
                    mine=pd.Series((p-y)**2).groupby(sub).mean(); z=e[(e.trial==tr)&(e.rep==r)].set_index('sub').mse.reindex(mine.index); worst=max(worst,(mine/z-1).abs().max()); A+=[(q,n,k,r,s,v) for s,v in mine.items()]
print('largest relative difference in per-site error: %.1e over %d comparisons'%(worst,len(A)))
