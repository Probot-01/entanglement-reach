"""Re-analysis of the stored errors, main interval = groups and repeats resampled together."""
import numpy as np,pandas as pd,json,sys
from concurrent.futures import ProcessPoolExecutor
H="../"; dt={"kind":str,"group":str,"sub":str}
A=pd.concat([pd.read_csv(H+"field_test_1/scores_final.csv.gz",dtype=dt),pd.read_csv(H+"field_test_2/scores_final.csv.gz",dtype=dt)])
A=A[(A['where']=="unseen")]; A['l']=np.log(A.mse)
x=pd.read_csv(H+"entanglement_and_gate_size/scores_1b.csv.gz",dtype=dt)
print('1b file',x.columns.tolist(),x.name.unique() if 'name' in x else '')
print(A.groupby(['name','net','kind']).n.unique().unstack('kind').to_string()[:3000])
A.to_pickle('/root/w/unseen.pkl')
