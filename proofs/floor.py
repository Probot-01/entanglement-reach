"""Error floor of Proposition 1 for the simulated targets (unit variance before the shift), by quadrature, beside the measured error of too small ranges."""
import numpy as np,pandas as pd,sys,os,glob
sys.path.insert(0,'/root/e6'); os.chdir('/root/e6')
import sim6 as E
f=np.linspace(-14,14,4001)
def var(typ,c,m,s): p=np.exp(-(f-m)**2/2/s**2); p/=p.sum(); v=E.h(f[:,None],np.array([typ]),np.array([c]))[:,0]; a=p@v; return p@(v-a)**2
S=[('none',0,1)]+[('mean',m,1) for m in(.5,1,1.5)]+[('spread',0,s) for s in(.5,1.5,2)]
print('representable: nu, floor k=2, floor k=3'); O={}
for a,m,s in S:
    nu=(var(0,0,m,s)+var(0,0,-m,s))/2; O[a,m if a!='spread' else s]=(nu,nu**2,nu**3); print(a,m,s,round(nu,4),round(nu**2,4),round(nu**3,4))
# rough family: exact floor per repeat
B=20261224; r2={}
for k in(2,3):
    for n in(400,):
        for r in range(30):
            d=E.data('rough',k,n,r,B)
            for a,m,s in S:
                nu=[var(d['typ'][i],d['c'][i],m*d['sg'][i],s) for i in range(6)]; r2.setdefault((k,a,m,s),[]).append(sum(w*w*np.prod([nu[i] for i in T]) for w,T in zip(d['w'],E.terms(k))))
for q,v in r2.items(): print('rough',q,'mean floor',round(np.mean(v),4))
