"""Separate check of the main result: own scoring code, the slow circuit of experiments 1 and 2, no use of score3.py. Also simple variations."""
import numpy as np,pandas as pd,torch,json,exp1 as E; torch.set_num_threads(2); E.R=20; PK=json.load(open('PICKS.json'))
def pred(D,x):
    S=D['state']; k=D['job'][3]; g=E.Net(k,0,1); 
    for a,b in(('w','g.w'),('ph','g.ph'),('th','g.th'),('v','g.v'),('b2','g.b2')): getattr(g,a).data=S[b]
    R,B,T,_=x.shape; f=x.reshape(R,B*T,6); z=g.z(f); A=torch.tanh(z*g.v[:,None,0]+g.b2[:,None,0]); C=torch.tanh(z*g.v[:,None,1]+g.b2[:,None,1]); q=((1+A)*f+C).view(R,B,T,6); t=((torch.arange(T)-(T-1)/2)/2.3).view(1,1,T,1).expand(R,B,T,1); q=torch.cat([q,t],-1)
    out=[]
    for r in range(R):   # one repeat at a time with torch's own layers
        c1=torch.nn.functional.linear(q[r],S['t.wi'][r].T,S['t.bi'][r,0]).transpose(1,2)
        for l in range(3):
            W=S[f't.w.{l}'][r].reshape(3,24,24).permute(2,1,0).flip(-1); y=torch.nn.functional.conv1d(torch.nn.functional.pad(c1,(2*2**l,0)),W.flip(-1) if False else W,S[f't.b.{l}'][r,0],dilation=2**l) if FL else torch.nn.functional.conv1d(torch.nn.functional.pad(c1,(2*2**l,0)),W.flip(-1),S[f't.b.{l}'][r,0],dilation=2**l)
            c1=c1+torch.relu(torch.nn.functional.batch_norm(y,S['t.m'][l,r,0],S['t.v'][l,r,0],S['t.g'][l,r,0],S['t.d'][l,r,0],False))
        out.append(torch.nn.functional.linear(c1.mean(2),S['t.wo'][r].T,S['t.bo'][r,0])[:,0])
    return torch.stack(out)
FL=False; res=[]
old=pd.read_csv('fm/scores_final.csv.gz',dtype={'kind':str,'group':str}); old=old[(old['where']=='unseen')&(old.net=='tcn')]
for name,V,f,g,sub,cap in(('wheat','ndvi fpar temp water rain rad','wheat3_test','cc','cc',3000),('sap','ta vpd light wind rain30 daylen','sap3_test','place','site',300)):
    d=pd.read_csv(f'/root/d/{f}.csv'); d=d[d[sub].isin(('AU EL LT PT EE LV BE'.split() if name=='wheat' else sorted(d[sub].unique())[::5]))]; d=pd.concat([q.sample(min(len(q),cap),random_state=0) for _,q in d.groupby(sub)]).reset_index(drop=True); order=PK[name]['qubit_order']; X=np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in order],-1)
    for n in(400,1600):
        for k in(str(PK[name]['K']),'6'):
            L=[torch.load(f'runs/{name}_{n}_tcn_{k}_{t}.pt',weights_only=False) for t in(0,1,2)]; b=np.argmin([l['val'] for l in L],0); P=np.zeros((20,len(d)))
            for t in range(3):
                D=L[t]; x=torch.tensor(np.stack([np.clip((X-D['mu'][r])/D['sd'][r],-8,8) for r in range(20)]),dtype=torch.float32)
                with torch.no_grad(): p=torch.cat([pred(D,c) for c in x.split(400,1)],1).numpy()
                for r in np.where(b==t)[0]: P[r]=p[r]*D['b'][r]+D['a'][r]
            e=pd.DataFrame(((P-d.y.values)**2).T).assign(g=d[g].astype(str).values,s=d[sub].values).groupby(['g','s']).mean(); e.columns=range(20); e=e.stack().rename('mse').reset_index(); e.columns=['group','sub','rep','mse']; res.append(e.assign(name=name,n=n,kind='pick' if k!='6' else '6',k=k))
z=pd.concat(res); m=z.merge(old,left_on=['name','n','k','rep','sub'],right_on=['name','n','kind','rep','sub'],suffixes=('','_o')); print('rows',len(z),len(m),'largest relative difference in error to score3.py: %.1e'%(m.mse/m.mse_o-1).abs().max()); z.to_csv('recheck.csv',index=False)

