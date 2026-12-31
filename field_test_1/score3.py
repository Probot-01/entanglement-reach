"""Experiment 3: predictions and tests. Written before any unseen group was opened.
usage: score3.py predict practice|final      score3.py test
practice = predicts the set-aside rows of the training groups only. final = unseen groups too (needs OPEN_UNSEEN=yes)."""
import sys,os,glob,json,numpy as np,pandas as pd,torch,pick3 as P,train3 as T
from multiprocessing import Pool
OPEN=os.environ.get('OPEN_UNSEEN')=='yes'; WT='AU EL LT PT FI EE LV'.split()
def unseen(name):
    """X, y, group of the unseen rows; group = unit that is resampled (country or place), sub = averaged first (site)"""
    if name=='wheat':
        assert OPEN; d=pd.read_csv('/root/d/wheat3_test.csv'); d=pd.concat([g.sample(min(len(g),3000),random_state=0) for _,g in d.groupby('cc')]); V=['ndvi','fpar','temp','water','rain','rad']; return np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in V],-1),d.y.values.astype(float),d.cc.values,d.cc.values
    if name=='sap':
        assert OPEN; d=pd.read_csv('/root/d/sap3_test.csv'); d=pd.concat([g.sample(min(len(g),300),random_state=0) for _,g in d.groupby('site')]); V=['ta','vpd','light','wind','rain30','daylen']; return np.stack([d[[f'{v}{t}' for t in range(8)]].values for v in V],-1),d.y.values,d.place.astype(str).values,d.site.values
    if name[:5]=='maize':
        import run_final as F,run_m as R; H=P.H; s=name[6:]; o=[c for c in F.SOUND if c!=s]; f=pd.read_csv(H+'maize/plots.csv'); key=['loc','exp','range','row']; d=R.load(); y=d[key].merge(f[key].assign(y=F.stress(f,o)),on=key,validate='1:1').y.values; V=['ndvi_d','ndre_d','gndvi_d','nir_d','day']
        X=np.stack([d[[f'{v}{t}' for t in range(1,7)]].values for v in V]+[np.repeat(d.poundsOfNitrogenPerAcre.values[:,None],6,1)],-1).astype(float); k=(d['loc']==s).values&np.isfinite(X).all((1,2)); return X[k],y[k].astype(float),d['loc'].values[k],d['loc'].values[k]
    import pyreadr; d=list(pyreadr.read_r(P.H+'three_input_search/barley_hordeum.rda').values())[0]; d=d[np.isfinite(d.timeAf.astype(float))]; w,v=name[7:].split('='); d=d[d[w]==float(v)]; g=np.array([name[7:]]*len(d)); return d[['temp','water','timeAf']].values.astype(float)[:,None],d.nCum.astype(float).values/d.nViable.astype(float).values,g,g
def one(a):
    f,final=a; torch.set_num_threads(1); D=torch.load(f,weights_only=False); name,n,net,kind,trial,_,_=D['job']; Z=P.load(name); o=T.order(name,Z['names']); m=T.Net(net,kind,trial,Z['X'].shape[1],T.pickK(name)); m.load_state_dict(D['state']); m.eval(); rows=[]
    S=[('familiar',Z['X'],Z['y'],Z['hold'],Z['hold'])]+([('unseen',*unseen(name))] if final or name[:5] not in('wheat','sap') else [])
    for where,X,y,g,sub in S:
        if where=='familiar': k=np.random.default_rng(777).random(len(y))<.2; X,y,g,sub=X[k],y[k],g[k],sub[k]; k=P.even(np.random.default_rng(778),np.arange(len(y)),g,3000); X,y,g,sub=X[k],y[k],g[k],sub[k]
        x=torch.tensor(np.stack([np.clip((X[:,:,o]-D['mu'][r])/D['sd'][r],-8,8) for r in range(T.R)]),dtype=torch.float32)
        with torch.no_grad(): p=torch.cat([m(c) for c in x.split(500,1)],1).numpy()*np.array(D['b'])[:,None]+np.array(D['a'])[:,None]
        P.NTR=n; e=(p-y)**2; q=(np.array(D['a'])[:,None]-y)**2
        for s in np.unique(sub):
            i=sub==s
            for r in range(T.R): rows.append((name,n,net,kind,trial,r,where,g[i][0],s,i.sum(),e[r,i].mean(),q[r,i].mean(),D['val'][r]))
    return pd.DataFrame(rows,columns='name n net kind trial rep where group sub m mse const val'.split())
def held(name,r): D=P.load(name); P.NTR=400; va=P.repeat(D,name,r)[1]; return set(D['hold'][va])
def predict(mode):
    F=sorted(glob.glob('runs/*.pt')); print(len(F),'trained models')
    with Pool(4) as p: d=pd.concat(p.imap_unordered(one,[(f,mode=='final') for f in F],8))
    H=pd.concat([pd.DataFrame([(n,r,g,1) for r in range(T.R) for g in held(n,r)],columns=['name','rep','group','held']) for n in('wheat','sap')]); d=d.merge(H,on=['name','rep','group'],how='left'); d=d[~((d['where']=='familiar')&(d.held==1))].drop(columns='held')   # familiar = groups this repeat trained on
    k=['name','n','net','kind','rep']; t=d.drop_duplicates(k+['trial']); assert (t.groupby(k).trial.nunique()==3).all(); d=d.merge(t.loc[t.groupby(k).val.idxmin(),k+['trial']],on=k+['trial']); d.to_csv(f'scores_{mode}.csv.gz',index=False); print(d.groupby(['name','where']).group.nunique().unstack().to_string())
# ---------- tests ----------
B=10000
def boot(L):      # L: list of per-group value arrays, one per dataset; datasets count equally
    r=np.random.default_rng(0); L=[np.asarray(v) for v in L]; m=np.mean([v.mean() for v in L]); s=np.mean([v[r.integers(0,len(v),(B,len(v)))].mean(1) for v in L],0); return m,*np.percentile(s,[2.5,97.5]),2*min((s>=0).mean(),(s<=0).mean())
sh=lambda t:'%.3f [%.3f, %.3f]'%tuple(np.exp(t[:3]))
class S:
    def __init__(s,f): s.d=pd.read_csv(f,dtype={'kind':str,'group':str}); s.d['l']=np.log(s.d.mse)
    def tab(s,name,net,ns,where='unseen',reps=None):   # log error by group and model: averaged over repeats and sizes, then sites within a place
        d=s.d[(s.d.name==name)&s.d.net.isin([net,'plain'])&s.d.n.isin(ns)&(s.d['where']==where)]; d=d if reps is None else d[d.rep.isin(reps)]; t=d.pivot_table(index=['group','sub'],columns='kind',values='l'); return t.groupby('group').mean()
def test(f):
    s=S(f); K={q:str(T.pickK(q)) for q in('wheat','sap')}; Z=(400,1600); main=['wheat','sap']
    G=lambda q,a,b,net='tcn',ns=Z:(lambda t:(t[a]-t[b]).values)(s.tab(q,net,ns))
    m=boot([G(q,K[q],'6') for q in main]); print('MAIN: picked K / K=6, TCN, 400 and 1,600 rows:',sh(m),'p=%.4f'%m[3],'PASS' if m[2]<0 else 'NOT PASSED')
    for q in main: v=G(q,K[q],'6'); b=boot([v]); print('  ',q,'K =',K[q],sh(b),'lower in',(v<0).sum(),'of',len(v),'| own interval below 1:',b[2]<0)
    print('Useful rule? picked K / always K=2:',sh(boot([G(q,K[q],'2') for q in main])))
    print('\nEach part alone (picked K / K=6)')
    for q in main:
        for net in('tcn','linear'): print('  ',q,net,{n:sh(boot([G(q,K[q],'6',net,(n,))])) for n in(400,1600,5000)})
    print('linear layer, both datasets, 400 and 1,600:',sh(boot([G(q,K[q],'6','linear') for q in main]))); t=s.tab('wheat','tcn',Z); w=t.index.isin(WT); print('wheat without shared borders:',sh(boot([(t[K['wheat']]-t['6'])[w]])),'| bordering:',sh(boot([(t[K['wheat']]-t['6'])[~w]])))
    print('\nPicked K against every other model (below 1 = picked K better)')
    for net in('tcn','linear'):
        for o in['1','2','3','mix','tanh','prod','none','plain']: print('  ',net,o,'| both',sh(boot([G(q,K[q],o,net) for q in main])),'|',{q:sh(boot([G(q,K[q],o,net)])) for q in main})
    # shift check: K best on familiar rows against K best on unseen groups, chosen on one half of the repeats, compared on the other
    KS=list('1236'); H=(range(0,20,2),range(1,20,2)); ex=[]; 
    for q in main:
        v=[]
        for a,b in(H,H[::-1]): f=s.tab(q,'tcn',Z,'familiar',a)[KS].mean().idxmin(); u=s.tab(q,'tcn',Z,'unseen',a)[KS].mean().idxmin(); t=s.tab(q,'tcn',Z,'unseen',b); v.append(t[f]-t[u]); print('\nshift check',q,'best on familiar K =',f,'| best on unseen K =',u,end='')
        ex.append(np.mean(v,0))
    b=boot(ex); print('\nextra error of the familiar choice:',sh(b),'SUPPORTED' if b[2]<np.log(1.05) else 'NOT SHOWN',{q:sh(boot([e])) for q,e in zip(main,ex)})
    # barley
    N=[x for x in s.d.name.unique() if x.startswith('barley')]; 
    for net in('tcn','linear'):
        nm=sorted(N); R=pd.concat([s.tab(x,net,Z) for x in nm]); pk=pd.Series({x[7:]:str(T.pickK(x)) for x in nm}).loc[R.index]; pv=np.array([R.at[i,k] for i,k in pk.items()])
        print('\nbarley',net,'picked K /',{o:sh(boot([pv-R[o].values])) for o in['6','1','2','mix','tanh','prod','none','plain']}); e=R.index.isin(['temp=8','temp=28','water=-1.5','water=0.0']); print('   against K=6: inner levels',sh(boot([(pv-R['6'].values)[~e]])),'| outermost',sh(boot([(pv-R['6'].values)[e]])),'| lower in',int((pv<R['6'].values).sum()),'of 12'); 
        if net=='tcn': print(np.exp(R[KS+['none','plain']]).round(4).to_string())
    print('\nmaize, picked K=2 /'); 
    for x in[x for x in s.d.name.unique() if x.startswith('maize')]: t=s.tab(x,'tcn',(1600,)); print('  ',x,{o:round(float(np.exp(t['2']-t[o]).iloc[0]),3) for o in['1','3','6','mix','tanh','prod','none','plain']})
    d=s.d[(s.d['where']=='unseen')&s.d.n.isin(Z)]; print('\nmean squared error on unseen groups, as a share of a constant guess'); g=d.groupby(['name','net','kind','group'])[['mse','const']].mean(); g=(g.mse/g.const).groupby(['name','net','kind']).mean().unstack(); print(g.loc[[i for i in g.index if i[0] in main or i[0][:5]=='maize']].round(3).to_string())
    for q in main: t=s.tab(q,'tcn',Z); c=s.d[(s.d.name==q)&(s.d['where']=='unseen')].drop_duplicates(['sub']).groupby('group').m.sum(); print('\n'+q+', per unseen group: error relative to K=6'); print(np.exp(t[['1','2','3','none','plain']].sub(t['6'],axis=0)).round(3).assign(rows=c).to_string())
if __name__=='__main__':
    predict(sys.argv[2]) if sys.argv[1]=='predict' else test(sys.argv[2])
