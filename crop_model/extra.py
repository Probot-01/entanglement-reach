import glob,itertools,numpy as np,pandas as pd,exp2 as X
S=pd.read_csv('/root/d/samples.csv'); a=pd.read_csv('/root/d/sim.csv').set_index('id'); L={2:a}
for w in (1,4): L[w]=pd.read_csv(f'/root/d/sim_w{w}.csv').set_index('id')
i=L[1].index; ok=(np.minimum.reduce([L[w].loc[i].pp.values for w in L])>=1000); f={w:(1-L[w].loc[i].y/L[w].loc[i].pp)[ok] for w in L}
for w in (1,4): print('wind',w,'n',ok.sum(),'correlation with 2 m/s %.3f'%np.corrcoef(f[2],f[w])[0,1],'mean loss %.2f vs %.2f'%(f[w].mean(),f[2].mean()))
s=S.set_index('id').loc[i][ok]
for w in L:
    q=s.join(L[w].loc[i][ok]); x=q[X.IN]; k,o,m,P=X.rule(((x-x.mean())/x.std()).values,((f[w]-f[w].mean())/f[w].std()).values,q.adm.values); print('wind',w,'rule K',k,'cv',np.round(m,3))
def shares(y):
    y=y.reshape([3]*6); V=np.zeros(7); T={}
    for r in range(1,7):
        for c in itertools.combinations(range(6),r):
            e=y
            for d in range(6): m=e.mean(d,keepdims=True); e=(e-m) if d in c else m
            V[r]+=(e**2).mean(); T[c]=(e**2).mean()
    return V[1:]/V.sum(),{c:v/V.sum() for c,v in T.items()}
A=[];P=[]
for p in sorted(glob.glob('/root/d/fact_*.pkl')):
    g,ad,y,d=pd.read_pickle(p); d=d.fillna(0); l=(1-d.y/d.pp.clip(lower=1)).clip(-1,1).values
    if l.std()<.01 or d.pp.mean()<1000: print('skipped',g,ad,y,round(l.std(),3),round(d.pp.mean())); continue
    s_,t=shares(l); A.append(s_); P.append(t); print(g,ad,y,'mean loss %.2f sd %.2f'%(l.mean(),l.std()),s_.round(3))
A=np.array(A); print(len(A),'places; mean shares',A.mean(0).round(3),'3+ mean %.3f max %.3f'%(A[:,2:].sum(1).mean(),A[:,2:].sum(1).max()),'2+ max %.3f'%A[:,1:].sum(1).max())
Q=pd.DataFrame(P).mean().sort_values(ascending=False); print({'+'.join(X.IN[j] for j in c):round(v,3) for c,v in Q.items() if len(c)>1 and v>.004})
