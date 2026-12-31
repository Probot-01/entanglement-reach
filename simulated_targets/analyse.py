"""usage: analyse.py MAINDIR. Best of 3 trials by validation, then the tests fixed in PLAN.md."""
import sys,glob,numpy as np,pandas as pd; import exp1 as E
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
d=pd.concat(pd.read_csv(f,dtype={'kind':str}) for f in glob.glob(sys.argv[1]+'/*.csv')); key=['fam','k','n','kind','rep']
t=d.groupby(key+['trial']).val.first().reset_index(); nt=t.groupby(key).trial.nunique(); assert (nt==3).all(),nt[nt!=3]
pick=t.loc[t.groupby(key).val.idxmin(),key+['trial']]; d=d.merge(pick,on=key+['trial']); d['s']=d['shift']+' '+d.level.astype(str); d['le']=np.log(d.err)
assert np.isfinite(d['le']).all() and (d.groupby(key+['s']).size()==1).all()
MAIN=['none 0.0','mean 0.5','mean 1.0','mean 1.5','spread 0.5','spread 1.5','spread 2.0','corr 0.3','corr 0.6']; EXT=['mean 2.0','mean 3.0','spread 0.25','spread 3.0','corr 0.9']
W=d.pivot_table(index=['fam','k','n','s','rep'],columns='kind',values='le'); B=np.random.default_rng(0).integers(0,30,(10000,30))
ci=lambda v:(v.mean(),*np.percentile(v[B].mean(1),[2.5,97.5]))
def floor(fam,k,n,r,s):
    D=E.data(fam,k,n,r,20261224); a,v=s.split(); v=float(v); x,c=E._f,1.
    if a=='mean': f=lambda i:(v*D['sg'][i],1.)
    elif a=='spread': f=lambda i:(0.,v)
    elif a=='corr': f=lambda i:(0.,np.sqrt(1-v)); c=np.sqrt((1-v)/(1+5*v))
    else: f=lambda i:(0.,1.)
    q=[]
    for i in range(6):
        m,sd=f(i); xx=(m+sd*x)[:,None]; hh=E.h(xx,D['typ'][i:i+1],D['c'][i:i+1])[:,0]; mu=E._p@hh; q.append(E._p@(hh-mu)**2)
    return c*sum(D['w'][j]**2*np.prod([q[i] for i in T]) for j,T in enumerate(E.terms(k)))
rows=[]
for (fam,k,n,s),g in W.groupby(['fam','k','n','s']):
    if fam=='noisy' and s not in MAIN+EXT: continue
    g=g.droplevel([0,1,2,3]).sort_index(); K=[c for c in '1236' if g[c].notna().all()] if fam!='noisy' else [str(k),'6']; m=g[str(k)].values; r=dict(fam=fam,k=k,n=n,s=s,main=s in MAIN)
    for z in K: r['e'+z]=np.exp(g[z].mean())
    r['r6'],r['lo6'],r['hi6']=np.exp(ci(m-g['6'].values)); r['wins6']=int((m<g['6'].values).sum()); r['am6']=np.exp(m).mean()/np.exp(g['6'].values).mean()
    if fam!='noisy':
        if k>1: r['r1'],r['lo1'],r['hi1']=np.exp(ci(m-g['1'].values))
        r['best']=min(K,key=lambda z:g[z].mean()); r['best_am']=min(K,key=lambda z:np.exp(g[z]).mean())
        r['under_floor']=30 if k==1 else sum(np.exp(m[i])<floor(fam,k,n,i,s) for i in range(30))
    rows.append(r)
R=pd.DataFrame(rows); R.to_csv('cells.csv',index=False); M=R[R.fam!='noisy']
A=M[M.main]; print('=== MAIN: K=k against K=6, cells',len(A),'passed (interval below 1):',int((A.hi6<1).sum()),'| K=k against K=1:',int((A[A.k>1].hi1<1).sum()),'of',int((A.k>1).sum()))
print('PASS' if (A.hi6<1).all() and (A[A.k>1].hi1<1).all() else 'NOT PASSED'); print('failed cells:\n',A[(A.hi6>=1)|(A.hi1>=1)][['fam','k','n','s','r6','lo6','hi6','wins6','r1','hi1','best']].round(3).to_string())
fl=A[A.under_floor==30]; print('cells where every repeat is under the floor (k=1 has none, counted):',len(fl),'passed',int((fl.hi6<1).sum()))
print('\nratio matched/K=6 with interval'); M=M.assign(t=M.apply(lambda r:f"{r.r6:.2f} [{r.lo6:.2f},{r.hi6:.2f}]{'' if r.hi6<1 else ' *'}",axis=1)); o=MAIN+EXT; print(M.pivot(index='s',columns=['fam','k','n'],values='t').loc[o].to_string())
print('\narithmetic-mean ratio'); print(M.pivot(index='s',columns=['fam','k','n'],values='am6').loc[o].round(2).to_string())
print('\nbest K, geometric mean'); print(M.pivot(index='s',columns=['fam','k','n'],values='best').loc[o].to_string()); print('\nbest K, arithmetic mean'); print(M.pivot(index='s',columns=['fam','k','n'],values='best_am').loc[o].to_string())
print('\nrepeats where matched error is under the too-small floor'); print(M[M.k>1].pivot(index='s',columns=['fam','k','n'],values='under_floor').loc[o].to_string())
print('\nerrors by K'); print(M[['fam','k','n','s','e1','e2','e3','e6']].round(3).to_string(index=False))
print('\nnoisy (exploratory)'); print(R[R.fam=='noisy'][['k','s','e1','e3','e6','r6','lo6','hi6']].round(3).to_string(index=False))
print('\ncontrols: geometric-mean error, no shift and mean 1'); print(d[d.fam.ne('noisy')&d.s.isin(['none 0.0','mean 1.0'])].pivot_table(index=['s','fam','k','n'],columns='kind',values='le').pipe(np.exp).round(3).to_string())
# does the choice stay right
q=W.drop('noisy',level=0)[list('1236')]; n0=q.xs('none 0.0',level='s').idxmin(axis=1); out=[]
for s in o:
    e=q.xs(s,level='s'); b=e.idxmin(axis=1); kk=pd.Series([str(i[1]) for i in e.index],e.index); at=lambda c:np.array([e.loc[i,c[i]] for i in e.index]); mn=e.min(axis=1).values
    out.append(dict(s=s,best_is_k=(b==kk).mean(),same_best_as_no_shift=(b==n0).mean(),cost_keep=np.exp((at(n0)-mn).mean()),cost_k=np.exp((at(kk)-mn).mean()),cost_1=np.exp((e['1']-mn).mean()),cost_6=np.exp((e['6']-mn).mean())))
print('\nchoice, all cells pooled, per repeat (cost = error relative to the best K of that repeat)'); print(pd.DataFrame(out).round(3).to_string(index=False))
# rule
def rule(D):
    X,Y=D['X'],D['Y']; n=len(Y); from itertools import combinations,product
    a=2*np.arctan(X); f=[np.cos(a),np.sin(a)]; cols=[np.ones(n)]; S=[1]
    for j in (1,2,3):
        for T in combinations(range(6),j):
            for z in product((0,1),repeat=j): cols.append(np.prod([f[z[i]][:,T[i]] for i in range(j)],0))
        S.append(len(cols))
    F=np.stack(cols,1); fo=np.arange(n)%5; best=[]
    for j in (1,2,3):
        G=F[:,:S[j]]; r=[]
        for lam in (.01,.1,1,10,100):
            e=np.zeros(n)
            for h in range(5):
                a_,b_=fo!=h,fo==h; e[b_]=(G[b_]@np.linalg.solve(G[a_].T@G[a_]+lam*np.eye(S[j]),G[a_].T@Y[a_])-Y[b_])**2
            r.append(e)
        best.append(min(r,key=lambda e:e.mean()))
    m=[e.mean() for e in best]; i=int(np.argmin(m)); th=m[i]+best[i].std()/np.sqrt(n); return next(j+1 for j in range(3) if m[j]<=th)
V=d[d.kind.isin(list('1236'))&d.fam.ne('noisy')&d.s.eq('none 0.0')].pivot_table(index=['fam','k','n','rep'],columns='kind',values='val'); P=pd.DataFrame({'valid':V.idxmin(axis=1)}); P['rule']=[str(rule(E.data(f,k,n,r,20261224))) for f,k,n,r in P.index]
kk=np.array([str(i[1]) for i in P.index]); print('\nrule: share picking K=k'); print(P.assign(rule=P['rule']==kk,valid=P.valid==kk).groupby(['fam','k','n']).mean().round(2).to_string()); print(pd.crosstab(kk,P['rule']))
for grp,ss in (('main shifts',MAIN[1:]),('no shift',MAIN[:1]),('extreme',EXT)):
    e=q[q.index.get_level_values('s').isin(ss)].groupby(['fam','k','n','rep']).mean().loc[P.index]; a=np.arange(len(e)); g=lambda c:e.values[a,[list('1236').index(x) for x in c]]; v={'rule':g(P['rule']),'validation':g(P.valid),'K=k':g(kk),'K=1':e['1'].values,'K=6':e['6'].values}
    print(grp,{z:round(float(np.exp(x.mean())),4) for z,x in v.items()}); D_=(v['rule']-v['validation']).reshape(-1,30).mean(0); print('  rule/validation %.3f [%.3f, %.3f]'%tuple(np.exp(ci(D_))))
