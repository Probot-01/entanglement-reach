import reana as Q,numpy as np
D=Q.D
L=dict(sap='1',fert='1',flux='2'); N=dict(sap='1',fert='1',flux='1')
c=lambda n,v:print(n,Q.ci(v)[0])
for o in('1','6'):
    c(f'linear, 3 sets, rule/{o}',[D(d,'linear',L[d],o) for d in L]); c(f'tcn, 3 sets, rule/{o}',[D(d,'tcn',N[d],o) for d in N]); c(f'both readouts, 3 sets rule/{o}',[(D(d,'linear',L[d],o)+D(d,'tcn',N[d],o))/2 for d in L])
for d in('sap','flux','fert'):
    c(f'{d} tcn 1/6',[D(d,'tcn','1','6')]); c(f'{d} lin rule/6',[D(d,'linear',L[d],'6')]); 
c('flux tcn 1/2',[D('flux','tcn','1','2')])
c('barley lin 3/1',[D('barley','linear','3','1')]); c('barley tcn 1/6',[D('barley','tcn','1','6')]); c('barley tcn 1/3',[D('barley','tcn','1','3')]); c('barley lin 3/6',[D('barley','linear','3','6')])
c('interaction flux',[D('flux','linear','2','1')-D('flux','tcn','2','1')]); c('interaction barley 3/1',[D('barley','linear','3','1')-D('barley','tcn','3','1')])
c('input rule/ aware, tcn 3 sets',[D('sap','tcn','1','1'),D('fert','tcn','1','1'),D('flux','tcn','2','1')])
