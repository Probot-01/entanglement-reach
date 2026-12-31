"""Fresh test: predictions and tests. Written before any unseen place was opened.
usage: score5.py predict practice|final RUNS      score5.py test SCORES.csv.gz
practice = set-aside rows of the training places only; final adds the unseen places (needs OPEN_UNSEEN=yes)."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,glob,json,numpy as np,pandas as pd,torch,pick5,pick3 as P,train3 as T
from multiprocessing import Pool
OPEN=os.environ.get('OPEN_UNSEEN')=='yes'; HERE=os.path.dirname(os.path.abspath(__file__))+'/'; DS=('fert','flux')
def unseen(name):
    assert OPEN,'unseen places are closed'; d=pd.read_csv(f'/root/w/{name}_test.csv'); X,_=pick5.frame(d,name); return X,d.y.values.astype(float),d.place.astype(str).values,(d.site if name=='flux' else d.place).astype(str).values
def one(a):
    f,final=a; torch.set_num_threads(1); D=torch.load(f,weights_only=False); name,n,net,kind,trial,_,_=D['job']; Z=P.load(name); o=T.order(name,Z['names']); m=T.Net(net,kind,trial,Z['X'].shape[1],T.pickK(name)); m.load_state_dict(D['state']); m.eval(); rows=[]
    k=np.random.default_rng(777).random(len(Z['y']))<.2; i=np.where(k)[0]; i=P.even(np.random.default_rng(778),i,Z['hold'],3000); S=[('familiar',Z['X'][i],Z['y'][i],Z['hold'][i],Z['hold'][i])]+([('unseen',*unseen(name))] if final else [])
    for where,X,y,g,sub in S:
        x=torch.tensor(np.stack([np.clip((X[:,:,o]-D['mu'][r])/D['sd'][r],-8,8) for r in range(T.R)]),dtype=torch.float32)
        with torch.no_grad(): p=torch.cat([m(c) for c in x.split(500,1)],1).numpy()*np.array(D['b'])[:,None]+np.array(D['a'])[:,None]
        e=(p-y)**2; q=(np.array(D['a'])[:,None]-y)**2; code,u=pd.factorize(sub); w=np.bincount(code); first=[g[np.argmax(code==j)] for j in range(len(u))]
        for r in range(T.R):
            a1,b1=np.bincount(code,e[r])/w,np.bincount(code,q[r])/w
            rows+=[(name,n,net,kind,trial,r,where,first[j],u[j],w[j],a1[j],b1[j],D['val'][r]) for j in range(len(u))]
    return pd.DataFrame(rows,columns='name n net kind trial rep where group sub m mse const val'.split())
def predict(mode,runs):
    F=sorted(glob.glob(runs+'/*.pt')); assert len(F)==len(json.load(open(HERE+'jobs.json'))),len(F)
    with Pool(4) as p: d=pd.concat(p.imap_unordered(one,[(f,mode=='final') for f in F],4))
    H=[]
    for name in DS:
        D=P.load(name)
        for n in(400,1600):
            P.NTR=n
            for r in range(T.R): H+=[(name,n,r,g,1) for g in set(D['hold'][P.repeat(D,name,r)[1]])]
    d=d.merge(pd.DataFrame(H,columns=['name','n','rep','group','held']),on=['name','n','rep','group'],how='left'); d=d[~((d['where']=='familiar')&(d.held==1))].drop(columns='held')     # familiar = places this repeat trained on
    k=['name','n','net','kind','rep']; t=d.drop_duplicates(k+['trial']); assert (t.groupby(k).trial.nunique()==3).all(); d=d.merge(t.loc[t.groupby(k).val.idxmin(),k+['trial']],on=k+['trial']); d.to_csv(f'scores_{mode}.csv.gz',index=False); print(d.groupby(['name','where'])[['group','sub']].nunique().to_string())
B=10000
def boot(L):       # one array of per-place values per dataset; datasets count equally
    r=np.random.default_rng(0); L=[np.asarray(v) for v in L]; m=np.mean([v.mean() for v in L]); s=np.mean([v[r.integers(0,len(v),(B,len(v)))].mean(1) for v in L],0); return m,*np.percentile(s,[2.5,97.5])
sh=lambda t:'%.3f [%.3f, %.3f]'%tuple(np.exp(t[:3]))
def verdict(b): return 'below 1' if b[2]<0 else 'ABOVE 1' if b[1]>0 else 'includes 1'
def test(f):
    d=pd.read_csv(f,dtype={'kind':str,'group':str,'sub':str}); d['l']=np.log(d.mse); PK=json.load(open(HERE+'PICKS.json')); K={q:('1b' if PK[q]['K']==1 else str(PK[q]['K'])) for q in DS}; Z=(400,1600); main=[q for q in DS if PK[q]['passes']]
    def tab(q,net='tcn',ns=Z,where='unseen',reps=None,keep=None):
        e=d[(d.name==q)&d.net.isin([net,'plain'])&d.n.isin(ns)&(d['where']==where)]; e=e if reps is None else e[e.rep.isin(reps)]; e=e if keep is None else e[e['sub'].isin(keep)]
        return e.pivot_table(index=['group','sub'],columns='kind',values='l').groupby('group').mean()
    G=lambda q,a,b,**z:(lambda t:(t[a]-t[b]).values)(tab(q,**z)); W=['unseen'] if (d['where']=='unseen').any() else []
    for where in W+['familiar']:
        print(f'\n===== {where} places =====  picked: {K}, datasets that decide: {main}'); b=boot([G(q,K[q],'6',where=where) for q in main])
        if where=='unseen': print('MAIN TEST picked K / K=6:',sh(b),'->','CONFIRMED' if b[2]<0 else 'CONTRADICTED' if b[1]>0 else 'NOT CONFIRMED')
        else: print('picked K / K=6:',sh(b))
        for q in DS:
            v=G(q,K[q],'6',where=where); b=boot([v]); print('  ',q,sh(b),verdict(b),'| lower in',(v<0).sum(),'of',len(v),'places | median %.3f'%np.exp(np.median(v)))
        print('picked K against each other model')
        for net in('tcn','linear'):
            for o in['1b','1','2','3','6','mix','tanh','prod','none','plain']: print('  ',net,o,{q:sh(boot([G(q,K[q],o,net=net,where=where)])) for q in DS if K[q]!=o})
        print('by size, against K=6',{(q,net,n):sh(boot([G(q,K[q],'6',net=net,ns=(n,),where=where)])) for q in DS for net in('tcn','linear') for n in Z})
        e=d[(d['where']==where)]; g=e.groupby(['name','net','kind','group'])[['mse','const']].mean(); print('error as a share of a constant guess (mean over places)'); print((g.mse/g.const).groupby(['name','net','kind']).mean().unstack().round(3).to_string())
    if not W: return
    print('\n===== is a middle range useful? =====')
    for q in DS:
        if K[q]=='1b': print('  ',q,'pick is 1: question does not apply'); continue
        a,b=boot([G(q,K[q],'6')]),boot([G(q,K[q],'1b')]); print('  ',q,'against K=6',sh(a),'| against 1b',sh(b),'->','SUPPORTED' if a[2]<0 and b[2]<0 else 'NOT SUPPORTED')
    print('\n===== does the best range move? ====='); KS=['1b','2','3','6']; H=(range(0,20,2),range(1,20,2)); ex=[]
    for q in DS:
        v=[]
        for a,b in(H,H[::-1]): x=tab(q,where='familiar',reps=a)[KS].mean().idxmin(); u=tab(q,reps=a)[KS].mean().idxmin(); t=tab(q,reps=b); v.append(t[x]-t[u]); print('  ',q,'best on familiar',x,'| best on unseen',u)
        ex.append(np.mean(v,0)); print('     extra error of the familiar choice',sh(boot([ex[-1]])))
    print('   both',sh(boot(ex)))
    print('\n===== planned side results ====='); I=pd.read_csv(HERE+'flux_sites.csv').set_index('sitename'); far=set(I.index[I.near_sapfluxnet_km>50]); cro=set(I.index[I.igbp_land_use=='CRO'])
    for n,s in(('carbon uptake, places away from SAPFLUXNET',far),('carbon uptake, crop towers',cro)): t=tab('flux',keep=s); print('  ',n,len(t),'places',{o:sh(boot([(t[K['flux']]-t[o]).values])) for o in('6','1b')})
    q=pd.read_csv(HERE+'fert_places.csv').set_index('place').region; t=tab('fert'); print('   fertiliser by region',{r:sh(boot([(t[K['fert']]-t['6'])[t.index.map(q)==r].values])) for r in('ESA','WA')}); print('   both datasets whatever the entry check:',sh(boot([G(x,K[x],'6') for x in DS])))
    print('\nfertiliser, each unseen place: error relative to K=6'); print(np.exp(t[['1b','1','2','3','none','plain']].sub(t['6'],axis=0)).round(3).to_string())
if __name__=='__main__':
    predict(*sys.argv[2:4]) if sys.argv[1]=='predict' else test(sys.argv[2])
