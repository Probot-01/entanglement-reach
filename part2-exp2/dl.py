import sys,os,pickle,struct,zlib,time; sys.path.insert(0,'../cybench'); import rc
from concurrent.futures import ThreadPoolExecutor
O='/root/d/cy/'; r=rc.R(rc.U,rc.n); C=8_000_000
J=[i for i in pickle.load(open(O+'idx.pkl','rb')) if '/maize/' in i[0] and os.path.basename(i[0]).startswith(('soil_maize','crop_calendar','location','meteo')) and not i[0].endswith('meteo_maize_BR.csv')]
J.sort(key=lambda i:i[2])
def one(i,ex=None):
    n,o,c,u=i; p=O+os.path.basename(n)
    if os.path.exists(p): return
    h=r.get(o,o+30); nl,el=struct.unpack('<HH',h[26:30]); m=struct.unpack('<H',h[8:10])[0]; a=o+30+nl+el; z=zlib.decompressobj(-15); w=0; f=open(p+'.part','wb'); g=lambda k:r.get(k,min(a+c,k+C))
    for D in (ex.map(g,range(a,a+c,C)) if ex else map(g,range(a,a+c,C))): q=z.decompress(D) if m else D; f.write(q); w+=len(q)
    f.close(); assert w==u,(n,w,u); os.rename(p+'.part',p); print(n,flush=True)
with ThreadPoolExecutor(8) as ex: list(ex.map(one,[i for i in J if i[2]<2e7]))
with ThreadPoolExecutor(8) as ex: [one(i,ex) for i in J if i[2]>=2e7]
print('ALL')
