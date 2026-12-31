"""usage: analyse2.py MAINDIR   tests as fixed in PLAN.md"""
import sys,glob,numpy as np,pandas as pd; pd.set_option('display.width',220)
d=pd.concat(pd.read_csv(f,dtype={'kind':str}) for f in glob.glob(sys.argv[1]+'/*.csv')); key=['n','kind','f','s']; t=d.groupby(key+['trial']).val.first().reset_index(); assert (t.groupby(key).trial.nunique()==3).all()
d=d.merge(t.loc[t.groupby(key).val.idxmin(),key+['trial']],on=key+['trial']); d['l']=np.log(d.mse); I=['n','f','s','g']
W=d.pivot_table(index=I,columns='kind',values='l'); M=d.pivot_table(index=I,columns='kind',values='mse'); V=d.pivot_table(index=I,columns='kind',values='val'); k=d.drop_duplicates(I).set_index(I).k.loc[W.index].astype(str).values; KS=list('1236')
def add(name,pick,base=''):
    for A in (W,M): A[name]=[A.at[i,base+p] for i,p in zip(A.index,pick)]
add('rule',k); add('prodK',k,'prod'); add('valid',V[KS].idxmin(axis=1).values)
rng=np.random.default_rng(0); B=rng.integers(0,27,(10000,27)); C=rng.integers(0,9,(10000,9))
def cmp(a,b,n=None):
    x=W[a]-W[b]; x=x if n is None else x.xs(n,level='n'); g=x.groupby('g').mean().sort_index(); assert len(g)==27; v=g.values; c=v.reshape(9,3).mean(1); lo,hi=np.percentile(v[B].mean(1),[2.5,97.5]); cl,ch=np.percentile(c[C].mean(1),[2.5,97.5]); return (*np.exp([v.mean(),lo,hi]),*np.exp([cl,ch]),int((v<0).sum()),hi,lo)
sh=lambda a,b,n=None:"%.3f [%.3f, %.3f] | by climate [%.3f, %.3f] | lower in %d of 27 groups"%cmp(a,b,n)[:6]
m=W[KS].groupby('g').mean().mean(); bk=m.idxmin(); print('K picked by the rule, share',pd.Series(k).value_counts(normalize=True).round(3).to_dict()); print('per n',pd.crosstab(W.index.get_level_values('n'),k).to_string())
a=cmp('rule','6'); b=cmp('rule',bk); print('\nMAIN rule/K=6 :',sh('rule','6')); print('best single K:',bk,'| rule/best:',sh('rule',bk)); print('PASS' if a[6]<0 and not b[7]>0 else 'NOT PASSED','(a)',a[6]<0,'(b)',not b[7]>0)
for n in (400,1600): print(n,'rule/6',sh('rule','6',n)); print('    ',{f'{z}/6':sh(z,'6',n).split(' |')[0] for z in '123'})
print('\nother comparisons'); 
for q in ('valid','prodK','mix','tanh','none','plain'): print(f'rule/{q}',sh('rule',q))
print('\ngeometric-mean error by size'); print(np.exp(W.groupby(['n','g']).mean().groupby('n').mean()).round(3).T.to_string()); print('\nmean MSE by size (target variance about 1)'); print(M.groupby(['n','g']).mean().groupby('n').mean().round(3).T.to_string())
D=(M['rule']-M['6']).groupby('g').mean().values; print('\nMSE difference rule - 6: %.4f [%.4f, %.4f]'%(D.mean(),*np.percentile(D[B].mean(1),[2.5,97.5]))); print('\nper group, both sizes'); print(np.exp(W.groupby('g').mean())[KS+['rule','none','plain']].round(3).to_string())
