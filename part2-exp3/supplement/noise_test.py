import sys,glob,json,numpy as np,pandas as pd,score3 as S,train3 as T
d=pd.read_csv('noise_scores.csv.gz',dtype={'kind':str,'group':str,'sub':str}); d['l']=np.log(d.mse); f=pd.read_csv('scores_final.csv.gz',dtype={'kind':str,'group':str,'sub':str}); f=f[f['where']=='unseen']
e=d[d.shots==0].merge(f,on=['name','n','net','kind','rep','sub']); print('rows',len(d),'| exact scores against experiment 3, %d compared, largest relative difference %.1e'%(len(e),(e.mse_x/e.mse_y-1).abs().max()))
print(d.groupby(['name','kind']).size().unstack().to_string()); K={q:str(T.pickK(q)) for q in d.name.unique()}; main=['wheat','sap']; Z=(400,1600)
def tab(q,net,ns,c): x=d[(d.name==q)&(d.net==net)&d.n.isin(ns)&(d.shots==c[0])&(d.flip==c[1])]; return x.pivot_table(index=['group','sub'],columns='kind',values='l').groupby('group').mean()
C=[(0,0.)]+[(s,q) for s in(10000,1000,100) for q in(0,.02,.05)]; nm=lambda c:'exact' if not c[0] else '%6d shots, %d%% misread'%(c[0],100*c[1])
for net in('tcn','linear'):
    print(f'\n===== {net}: picked K / K=6, 400 and 1,600 rows'); 
    for c in C:
        t={q:tab(q,net,Z,c) for q in main}; v=[(t[q][K[q]]-t[q]['6']).values for q in main]; m=[(t[q][K[q]]-t[q]['mix']).values for q in main]; print('%-24s'%nm(c),'both',S.sh(S.boot(v)),'| wheat',S.sh(S.boot(v[:1])),'| sap',S.sh(S.boot(v[1:])),'| picked K / mix, both',S.sh(S.boot(m)))
    for n in Z: print(' rows',n,{nm(c):'%.3f'%np.exp(np.mean([(tab(q,net,(n,),c)[K[q]]-tab(q,net,(n,),c)['6']).mean() for q in main])) for c in C[:1]+[(1000,.02),(100,.05)]})
    print(f'----- {net}: error with noise / exact error, and picked K / no gate')
    for q in main:
        a=tab(q,net,Z,(0,0.)); ng=f[(f.name==q)&(f.net==net)&(f.kind=='none')&f.n.isin(Z)].assign(l=lambda x:np.log(x.mse)).pivot_table(index=['group','sub'],values='l').groupby('group').mean().l
        for c in C: t=tab(q,net,Z,c); print('  %-6s%-24s'%(q,nm(c)),'  '.join('%s %.3f'%(k,np.exp((t[k]-a[k]).mean())) for k in['1','2','3','6','mix']),'| best K',t[list('1236')].mean().idxmin(),'| picked / no gate',S.sh(S.boot([(t[K[q]]-ng).values])))
    print(f'----- {net}: supporting sets, picked K / K=6 (mean of groups, no interval: few groups)')
    for w in('barley','maize'):
        for c in C[:1]+[(10000,0.),(1000,.02),(100,.05)]:
            r={q:float((lambda t:(t[K[q]]-t['6']).mean())(tab(q,net,(400,1600) if (d[(d.name==q)].n.nunique()>1) else tuple(d[d.name==q].n.unique()),c))) for q in K if q.startswith(w)}; print('  %-7s%-24s %.3f'%(w,nm(c),np.exp(np.mean(list(r.values())))),{k.split(':')[1]:round(np.exp(v),3) for k,v in r.items()})
