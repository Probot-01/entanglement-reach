import os,sys,torch,numpy as np
os.chdir(sys.argv[1]); sys.path.insert(0,sys.argv[1]); torch.set_num_threads(1)
import train3 as T
if sys.argv[1].endswith('r1'): import loader
else: import pick5
for net in('linear','tcn'):
    d,_=T.job('fert',1600,net,'6',1,2000,64); o=torch.load(f'../field_test_2/runs/fert_1600_{net}_6_1.pt',weights_only=False); print(sys.argv[1],net,'val new/old',np.round(d['val'][:5],4),np.round(o['val'][:5],4),'mean',d['val'].mean().round(4),o['val'].mean().round(4), 'max diff',abs(d['val']-o['val']).max())
