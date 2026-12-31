"""SAPFLUXNET: which sites were opened, which are reserved, and which have the six inputs. Reads the file index and the env_md (description) files only; no measurements."""
import sys,re,zipfile,io,numpy as np,pandas as pd; sys.path.insert(0,'../cybench'); import rc,urllib.request
from concurrent.futures import ThreadPoolExecutor
U="https://zenodo.org/api/records/3971689/files/0.1.5.zip/content"; n=int(urllib.request.urlopen(urllib.request.Request(U,headers={"Range":"bytes=0-0"})).headers["Content-Range"].split("/")[1])
z=zipfile.ZipFile(io.BufferedReader(rc.R(U,n),1<<20)); I={i.filename:i for i in z.infolist()}; P='0.1.5/csv/plant/'
def group(lim):
    S={}
    for f,i in I.items():
        m=re.match(P+r'(([A-Z]{3}_[A-Z0-9]{3}).*)_env_data.csv',f); q=P+m[1]+'_sapf_data.csv' if m else ''
        if m and q in I and i.file_size<lim and I[q].file_size<lim: S.setdefault(m[2],[]).append(m[1])
    return S
A=group(9e6); k=sorted(A); pick=list(np.random.default_rng(0).permutation(k)[:16]); print(len(k),'eligible for the pilot; opened:',sorted(pick))
F=group(9e99); rest=sorted(set(F)-set(pick)); print(len(F),'sites with plant-level data;',len(rest),'reserved')
import struct,zlib
R=rc.R(U,n)
def md(s):
    i=I[P+sorted(F[s])[0]+'_env_md.csv']; b=R.get(i.header_offset,i.header_offset+i.compress_size+400); a,x=struct.unpack('<HH',b[26:30]); b=b[30+a+x:30+a+x+i.compress_size]; d=pd.read_csv(io.BytesIO(zlib.decompress(b,-15) if i.compress_type==8 else b)); return dict(site=s,file=sorted(F[s])[0],nfiles=len(F[s]),mb=round(I[P+sorted(F[s])[0]+'_sapf_data.csv'].compress_size/1e6,1),**{c:str(d[c][0]) for c in d if c.startswith('env_')})
with ThreadPoolExecutor(6) as p: M=pd.DataFrame(list(p.map(md,sorted(F))))
M['opened']=M.site.isin(pick); M.to_csv('/root/d/sap_md.csv',index=False); print(M.columns.tolist()); print(M.head(3).T.to_string())
for c in M.columns:
    if c.startswith('env_') and M[c].nunique()<12: print(c,M[~M.opened][c].value_counts(dropna=False).to_dict())
seen={'AUS_ELL','BRA_CAX','CHE_DAV','CHN_HOR','GUF_GUY','PRT_MIT','USA_ORN','USA_SYL','ZAF_FRA'}; print('all 9 usable pilot sites are in the rebuilt list:',seen<=set(pick), sorted(seen-set(pick)))
h=lambda c:~M[c].isin(['Not provided','nan'])
M['six']=h('env_ta')&h('env_precip')&h('env_ws')&(h('env_sw_in')|h('env_ppfd_in'))&(h('env_vpd')|h('env_rh')); M['strict']=h('env_ta')&h('env_precip')&h('env_ws')&h('env_sw_in')&h('env_vpd'); print(M.groupby('opened')[['six','strict']].agg(['sum','size']))
M.to_csv('/root/d/sap_md.csv',index=False)
