"""six qubits: open chains (c) and second design (z) against the ring (PLAN_A part 1)"""
import glob,numpy as np,pandas as pd
H='../simulated_targets/main/'
F=glob.glob('runs/r6/*.csv')+[f for f in glob.glob(H+'*.csv') if f.split('/')[-1].split('_')[0] in('copy','rough') and f.split('/')[-1].split('_')[3] in'1236']
d=pd.concat(pd.read_csv(f,dtype={'kind':str}) for f in F); key=['fam','k','n','kind','rep']; t=d.groupby(key+['trial']).val.first().reset_index(); assert (t.groupby(key).trial.nunique()==3).all()
d=d.merge(t.loc[t.groupby(key).val.idxmin(),key+['trial']],on=key+['trial']); d['s']=d['shift']+' '+d.level.astype(str); d['le']=np.log(d.err)
MAIN=['none 0.0','mean 0.5','mean 1.0','mean 1.5','spread 0.5','spread 1.5','spread 2.0','corr 0.3','corr 0.6']; d=d[d.s.isin(MAIN)]
W=d.pivot_table(index=['fam','k','n','s','rep'],columns='kind',values='le'); B=np.random.default_rng(0).integers(0,30,(10000,30)); print(len(F))
def cmp(n,f):
    r=[]
    for i,g in W.groupby(['fam','k','n','s']):
        a,b=f(i[1]); 
        if a not in g or g[a].isna().any() or g[b].isna().any(): continue
        v=(g[a]-g[b]).values; m=v[B].mean(1); r.append((i[1],np.exp(v.mean()),np.exp(np.percentile(m,97.5)),np.exp(np.percentile(m,2.5))))
    r=np.array(r); print(f'{n:32s} conditions {len(r)} below1 {(r[:,2]<1).sum()} mean<1 {(r[:,1]<1).sum()} above1 {(r[:,3]>1).sum()} median {np.median(r[:,1]):.3f} range {r[:,1].min():.2f}-{r[:,1].max():.2f}',{int(k):round(float(np.median(r[r[:,0]==k,1])),3) for k in set(r[:,0])})
cmp('ring matched/full',lambda k:(str(k),'6')); cmp('chain matched/full',lambda k:(f'{k}c' if k==3 else str(k),'6c')); cmp('second matched/full',lambda k:('1' if k==1 else f'{k}z','6z')); cmp('full chain/ring',lambda k:('6c','6')); cmp('K3 chain/ring',lambda k:('3c','3')); cmp('second/ring matched',lambda k:(f'{k}z',str(k))); cmp('full second/ring',lambda k:('6z','6'))
def cells(f):
    for i,g in W.groupby(['fam','k','n','s']):
        a,b=f(i[1]); v=(g[a]-g[b]).values; m=v[B].mean(1); yield i,round(np.exp(v.mean()),2),np.exp(np.percentile(m,2.5))>1,np.exp(np.percentile(m,97.5))<1
q=list(cells(lambda k:('1' if k==1 else f'{k}z','6z'))); print('second design: above 1',[(c[0],c[1]) for c in q if c[2]]); print('not below, not above',[(c[0],c[1]) for c in q if not c[2] and not c[3]]); print('chain exception',[(c[0],c[1]) for c in cells(lambda k:(f'{k}c' if k==3 else str(k),'6c')) if not c[3]])
