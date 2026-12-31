"""Re-analysis for the review report. Intervals: (a) groups resampled, (b) groups and training repeats resampled together (crossed)."""
import numpy as np,pandas as pd,json,sys
A=pd.read_pickle('/root/w/unseen.pkl'); H="../"; dt={"kind":str,"group":str,"sub":str}
b=pd.read_csv(H+"entanglement_and_gate_size/scores_1b.csv.gz",dtype=dt); b=b[(b.kind=='1b')&(b['where']=='unseen')]; b['l']=np.log(b.mse); A=pd.concat([A,b])
A=A[~A.name.str.startswith('maize')]; A['ds']=A.name.str.split(':').str[0]
K={'wheat':'2','sap':'1','flux':'2','fert':'1','barley':'3'}; KL={**K,'fert':'1b'}
A=A[A.n.isin([400,1600])]
T={}
for (ds,net),g in A.groupby(['ds','net']):
    if ds=='barley': g=g.assign(group=g.name)
    if net=='plain': continue
    g=pd.concat([g,A[(A.ds==ds)&(A.net=='plain')].assign(group=lambda q:q.name if ds=='barley' else q.group)])
    m=g.groupby(['group','sub','rep','kind']).l.mean().groupby(['group','rep','kind']).mean().unstack('kind'); T[ds,net]={k:m[k].unstack('rep').values for k in m}
def ci(L,seed=0,B=10000):
    r=np.random.default_rng(seed); L=[v[~np.isnan(v).any(1)] for v in L]; m=np.mean([v.mean() for v in L]); a=[];w=[]
    for v in L:
        G,R=v.shape; W=r.multinomial(G,np.ones(G)/G,B)/G; a.append(W@v.mean(1)); 
        Q=r.multinomial(R,np.ones(R)/R,B)/R; w.append(((r.multinomial(G,np.ones(G)/G,B)/G)@v*Q).sum(1))
    f=lambda x:np.percentile(np.mean(x,0),[2.5,97.5]); return np.exp([m,*f(a),*f(w)]).round(3).tolist(),float((np.mean(w,0)>=0).mean())
out={}
def show(n,L): c,p=ci(L); out[n]=c; print(f'{n:58s} {c[0]:.3f} groups [{c[1]:.3f}, {c[2]:.3f}] groups+repeats [{c[3]:.3f}, {c[4]:.3f}] one-sided share {p:.4f}')
D=lambda ds,net,a,b:T[ds,net][a]-T[ds,net][b]
if __name__=='__main__':
    M=('wheat','sap','flux','fert')
    for net in('tcn','linear'):
        print('=====',net)
        for ds in(*M,'barley'):
            for o in('6','1','1b','2','3','mix','tanh','prod','none','plain'):
                if o!=K[ds] and o in T[ds,net]: show(f'{net} {ds} K={K[ds]} / {o}',[D(ds,net,K[ds],o)])
        show(f'{net} fert 1b / 6',[D('fert',net,'1b','6')])
        for o in('6','1','2','1b'):
            show(f'{net} four datasets chosen / {o}',[D(q,net,K[q],o) for q in M]); show(f'{net} first two chosen / {o}',[D(q,net,K[q],o) for q in M[:2]]); show(f'{net} second two (locked: fert 1b) / {o}',[D(q,net,KL[q],o) for q in M[2:]])
        show(f'{net} four datasets always 1 / 6',[D(q,net,'1','6') for q in M]); show(f'{net} four, locked gates (fert 1b) / 6',[D(q,net,KL[q],'6') for q in M])
    print('===== absolute: 1 - mse/const (mean over groups of ratio; and ratio of means)')
    for (ds,net),g in A[A.net!='plain'].groupby(['ds','net']):
        g=pd.concat([g,A[(A.ds==ds)&(A.net=='plain')]]); q=g.groupby(['kind','name','group'])[['mse','const']].mean(); r=1-q.mse/q.const; s=q.groupby('kind').mean()
        print(ds,net,'| pooled',(1-s.mse/s.const).round(3).to_dict(),'| median group',r.groupby('kind').median().round(3).to_dict())
    json.dump(out,open('/root/w/reana.json','w'),indent=1)
